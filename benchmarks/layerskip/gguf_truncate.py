"""GGUF layer truncation - minimum viable depth instrumentation.

Why this exists
---------------
The backend in use is a prebuilt llama.cpp (binaries + DLLs, no source), which exposes no
per-layer hidden state and no exit-depth flag. Rebuilding llama.cpp with CUDA is out of
scope for this gate, and a NumPy reimplementation is explicitly forbidden.

There is a third path that is both faithful and small: write a derived GGUF containing only
blocks 0..D-1 and set the architecture's block_count to D. llama.cpp then constructs a
genuinely D-layer graph - it embeds, runs D blocks, applies the final output_norm and the
tied head. Nothing is computed and discarded, so latency measured on it is true early-exit
latency, not a full forward pass wearing a costume.

What is copied verbatim
-----------------------
  * every non-block tensor (token_embd, output_norm, any rope/global tensors)
  * every blk.N.* tensor with N < D
  * all KV metadata, byte-for-byte, except `<arch>.block_count` which is rewritten to D
  * tensor dtypes, dims and order
Data is copied as raw bytes: no dequantization, no reordering, no float conversion.

Validation contract: truncating to D == L must reproduce the source model's perplexity
exactly. That is the test in this gate that proves the writer is faithful.
"""

from __future__ import annotations

import argparse
import struct
import sys
from pathlib import Path

GGUF_MAGIC = b"GGUF"
DEFAULT_ALIGNMENT = 32

# ggml type id -> (elements per block, bytes per block)
GGML_TYPE_SIZES = {
    0: (1, 4),      # F32
    1: (1, 2),      # F16
    2: (32, 18),    # Q4_0
    3: (32, 20),    # Q4_1
    6: (32, 22),    # Q5_0
    7: (32, 24),    # Q5_1
    8: (32, 34),    # Q8_0
    9: (32, 36),    # Q8_1
    10: (256, 84),  # Q2_K
    11: (256, 110), # Q3_K
    12: (256, 144), # Q4_K
    13: (256, 176), # Q5_K
    14: (256, 210), # Q6_K
    15: (256, 292), # Q8_K
    16: (256, 66),  # IQ2_XXS
    17: (256, 74),  # IQ2_XS
    18: (256, 98),  # IQ3_XXS
    19: (256, 50),  # IQ1_S
    20: (32, 18),   # IQ4_NL
    21: (256, 110), # IQ3_S
    22: (256, 82),  # IQ2_S
    23: (256, 136), # IQ4_XS
    24: (1, 1),     # I8
    25: (1, 2),     # I16
    26: (1, 4),     # I32
    27: (1, 8),     # I64
    28: (1, 8),     # F64
    29: (256, 56),  # IQ1_M
    30: (1, 2),     # BF16
    34: (256, 54),  # TQ1_0
    35: (256, 66),  # TQ2_0
}

# gguf metadata value type ids
KV_UINT8, KV_INT8, KV_UINT16, KV_INT16 = 0, 1, 2, 3
KV_UINT32, KV_INT32, KV_FLOAT32, KV_BOOL = 4, 5, 6, 7
KV_STRING, KV_ARRAY, KV_UINT64, KV_INT64, KV_FLOAT64 = 8, 9, 10, 11, 12

FIXED_KV_SIZE = {
    KV_UINT8: 1, KV_INT8: 1, KV_UINT16: 2, KV_INT16: 2,
    KV_UINT32: 4, KV_INT32: 4, KV_FLOAT32: 4, KV_BOOL: 1,
    KV_UINT64: 8, KV_INT64: 8, KV_FLOAT64: 8,
}


class Reader:
    def __init__(self, fh):
        self.fh = fh

    def u32(self):
        return struct.unpack("<I", self.fh.read(4))[0]

    def u64(self):
        return struct.unpack("<Q", self.fh.read(8))[0]

    def string(self):
        n = self.u64()
        return self.fh.read(n).decode("utf-8", "replace")


def skip_string(fh):
    n = struct.unpack("<Q", fh.read(8))[0]
    fh.seek(n, 1)


def skip_value(fh, vtype):
    """Advance past one metadata value of the given type."""
    if vtype in FIXED_KV_SIZE:
        fh.seek(FIXED_KV_SIZE[vtype], 1)
    elif vtype == KV_STRING:
        skip_string(fh)
    elif vtype == KV_ARRAY:
        elem_type = struct.unpack("<I", fh.read(4))[0]
        count = struct.unpack("<Q", fh.read(8))[0]
        if elem_type == KV_STRING:
            for _ in range(count):
                skip_string(fh)
        elif elem_type in FIXED_KV_SIZE:
            fh.seek(FIXED_KV_SIZE[elem_type] * count, 1)
        elif elem_type == KV_ARRAY:
            raise ValueError("nested arrays are not valid GGUF")
        else:
            raise ValueError(f"unhandled array element type {elem_type}")
    else:
        raise ValueError(f"unhandled metadata type {vtype}")


def tensor_nbytes(n_dims, dims, ttype):
    n_elem = 1
    for d in dims:
        n_elem *= d
    if ttype not in GGML_TYPE_SIZES:
        raise ValueError(f"unhandled ggml tensor type {ttype}")
    block_elems, block_bytes = GGML_TYPE_SIZES[ttype]
    if n_elem % block_elems:
        raise ValueError(f"tensor of {n_elem} elements is not a multiple of {block_elems}")
    return (n_elem // block_elems) * block_bytes


def pad_to(offset, alignment):
    rem = offset % alignment
    return offset if rem == 0 else offset + (alignment - rem)


def parse(src: Path):
    fh = open(src, "rb")
    if fh.read(4) != GGUF_MAGIC:
        raise ValueError("not a GGUF file")
    version = struct.unpack("<I", fh.read(4))[0]
    n_tensors = struct.unpack("<Q", fh.read(8))[0]
    n_kv = struct.unpack("<Q", fh.read(8))[0]

    kvs = []  # (key, type, raw_value_bytes)
    for _ in range(n_kv):
        key = Reader(fh).string()
        vtype = struct.unpack("<I", fh.read(4))[0]
        start = fh.tell()
        skip_value(fh, vtype)
        end = fh.tell()
        fh.seek(start)
        raw = fh.read(end - start)
        kvs.append((key, vtype, raw))

    tensors = []
    for _ in range(n_tensors):
        name = Reader(fh).string()
        n_dims = struct.unpack("<I", fh.read(4))[0]
        dims = list(struct.unpack("<" + "Q" * n_dims, fh.read(8 * n_dims)))
        ttype = struct.unpack("<I", fh.read(4))[0]
        offset = struct.unpack("<Q", fh.read(8))[0]
        tensors.append({"name": name, "dims": dims, "type": ttype, "offset": offset})

    alignment = DEFAULT_ALIGNMENT
    for key, vtype, raw in kvs:
        if key == "general.alignment":
            alignment = struct.unpack("<I", raw)[0]
    data_start = pad_to(fh.tell(), alignment)
    return fh, version, kvs, tensors, data_start, alignment


def block_index(name: str):
    if not name.startswith("blk."):
        return None
    try:
        return int(name.split(".")[1])
    except (IndexError, ValueError):
        return None


def truncate(src: Path, layers: int, out: Path, arch: str = "lfm3", quiet: bool = False):
    fh, version, kvs, tensors, data_start, alignment = parse(src)

    kept = []
    for t in tensors:
        b = block_index(t["name"])
        if b is None or b < layers:
            kept.append(t)

    dropped = len(tensors) - len(kept)
    block_count_key = f"{arch}.block_count"
    src_bc = None
    for key, vtype, raw in kvs:
        if key == block_count_key:
            src_bc = struct.unpack("<I", raw)[0]
    if src_bc is None:
        raise ValueError(f"{block_count_key} not found in {src}")

    # llama.cpp validates per-layer array metadata against block_count (e.g.
    # lfm3.attention.head_count_kv must have exactly block_count entries). Any fixed-size
    # array whose length equals the original block count is therefore per-layer and must be
    # sliced to D as well, or the truncated model is rejected at load time.
    sliced_keys = []
    new_kvs = []
    for key, vtype, raw in kvs:
        if vtype == KV_ARRAY and len(raw) >= 12:
            elem_type = struct.unpack("<I", raw[:4])[0]
            count = struct.unpack("<Q", raw[4:12])[0]
            if count == src_bc and elem_type in FIXED_KV_SIZE and layers != src_bc:
                elem_size = FIXED_KV_SIZE[elem_type]
                payload = raw[12:12 + elem_size * count]
                raw = struct.pack("<I", elem_type) + struct.pack("<Q", layers) + \
                      payload[:elem_size * layers]
                sliced_keys.append(key)
        new_kvs.append((key, vtype, raw))
    kvs = new_kvs

    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "wb") as dst:
        dst.write(GGUF_MAGIC)
        dst.write(struct.pack("<I", version))
        dst.write(struct.pack("<Q", len(kept)))
        dst.write(struct.pack("<Q", len(kvs)))

        for key, vtype, raw in kvs:
            kb = key.encode("utf-8")
            dst.write(struct.pack("<Q", len(kb)))
            dst.write(kb)
            dst.write(struct.pack("<I", vtype))
            if key == block_count_key:
                dst.write(struct.pack("<I", layers))
            else:
                dst.write(raw)

        new_offset = 0
        written = []
        for t in kept:
            nb = tensor_nbytes(len(t["dims"]), t["dims"], t["type"])
            written.append((t, nb, new_offset))
            new_offset = pad_to(new_offset + nb, alignment)

        for t, nb, off in written:
            name = t["name"].encode("utf-8")
            dst.write(struct.pack("<Q", len(name)))
            dst.write(name)
            dst.write(struct.pack("<I", len(t["dims"])))
            for d in t["dims"]:
                dst.write(struct.pack("<Q", d))
            dst.write(struct.pack("<I", t["type"]))
            dst.write(struct.pack("<Q", off))

        dst.write(b"\x00" * (pad_to(dst.tell(), alignment) - dst.tell()))

        # Tensor data begins here; each blob is written at its assigned offset, so any gap
        # left by alignment must be filled explicitly or every later tensor shifts.
        data_origin = dst.tell()
        for t, nb, off in written:
            want = data_origin + off
            cur = dst.tell()
            if cur > want:
                raise AssertionError(f"overran offset for {t['name']}: {cur} > {want}")
            if cur < want:
                dst.write(b"\x00" * (want - cur))
            fh.seek(data_start + t["offset"])
            dst.write(fh.read(nb))

    fh.close()
    if not quiet:
        print(f"{out.name}: layers={layers} tensors={len(kept)} (dropped {dropped}) "
              f"per-layer arrays sliced={sliced_keys or 'none'} "
              f"size={out.stat().st_size / 2**20:.1f} MiB")
    return {"out": str(out), "layers": layers, "tensors": len(kept), "dropped": dropped,
            "bytes": out.stat().st_size}


def data_section_start(path: Path):
    """Offset of the tensor-data section in a written file (for verification)."""
    fh, version, kvs, tensors, data_start, alignment = parse(path)
    fh.close()
    return data_start, tensors, alignment


def verify(dst_path: Path, src_path: Path, layers: int):
    """Confirm the derived file's kept tensors are byte-identical to the source's."""
    import hashlib

    d_start, d_tensors, _ = data_section_start(dst_path)
    s_start, s_tensors, _ = data_section_start(src_path)
    s_by_name = {t["name"]: t for t in s_tensors}

    mismatches = []
    checked = 0
    with open(dst_path, "rb") as df, open(src_path, "rb") as sf:
        for t in d_tensors:
            sx = s_by_name.get(t["name"])
            if sx is None or sx["dims"] != t["dims"] or sx["type"] != t["type"]:
                mismatches.append(t["name"])
                continue
            nb = tensor_nbytes(len(t["dims"]), t["dims"], t["type"])
            df.seek(d_start + t["offset"])
            sf.seek(s_start + sx["offset"])
            if hashlib.sha256(df.read(nb)).digest() != hashlib.sha256(sf.read(nb)).digest():
                mismatches.append(t["name"])
            checked += 1
    extra = [n for n in s_by_name if block_index(n) is not None and block_index(n) >= layers]
    return {"checked": checked, "mismatches": mismatches, "excluded_blocks": len(extra)}


def main(argv=None):
    ap = argparse.ArgumentParser(description="Truncate a GGUF to its first D transformer blocks.")
    ap.add_argument("--src", required=True)
    ap.add_argument("--layers", type=int, required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--arch", default="lfm3")
    ap.add_argument("--verify", action="store_true")
    a = ap.parse_args(argv)

    info = truncate(Path(a.src), a.layers, Path(a.out), a.arch)
    if a.verify:
        v = verify(Path(a.out), Path(a.src), a.layers)
        print(f"verify: {v['checked']} tensors byte-identical, "
              f"{len(v['mismatches'])} mismatches, {v['excluded_blocks']} tensor(s) of blocks >= {a.layers} excluded")
        if v["mismatches"]:
            print("MISMATCHES:", v["mismatches"][:10])
            return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
