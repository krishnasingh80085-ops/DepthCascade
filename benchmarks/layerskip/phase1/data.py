"""Synthetic structured language for the proxy.

A proxy transformer needs a task with real conditional structure, otherwise every
exit is equally uninformative and the ablations cannot separate. This one is
generated from a fixed transition table with known ground truth:

    t_t = table[ t_{t-1}, t_{t-5} ]                       for t >= 5

with 5% of targets replaced by a uniformly random symbol. Consequences that make
it a useful test-bed:

  * the target is deterministic given context at offsets 1 and 5, so a deep
    enough stack can approach the noise floor — final quality is measurable
  * predicting it requires attending to a specific earlier position, so shallow
    exits are genuinely worse than deep ones (a depth gradient exists)
  * injected-noise positions are *unpredictable by construction*, which gives an
    honest "difficult / information-bearing token" split that is independent of
    any model's confidence
"""

from __future__ import annotations

import torch


class SyntheticLanguage:
    def __init__(self, vocab: int = 1024, active: int = 256, noise: float = 0.05,
                 offsets: tuple[int, int] = (1, 5), table_seed: int = 1234,
                 table_kind: str = "switch4"):
        self.vocab = vocab
        self.active = active
        self.noise = noise
        self.offsets = offsets
        self.table_kind = table_kind
        g = torch.Generator().manual_seed(table_seed)
        # table[a, b] = next symbol. Fixed for every split, so train and val share
        # the same language and there is no leakage of anything but sequences.
        perm = torch.randperm(active, generator=g)
        a = torch.arange(active).view(-1, 1)
        b = torch.arange(active).view(1, -1)
        if table_kind == "arbitrary":
            self.table = perm[(a * 7 + b * 13) % active]
        elif table_kind == "switch4":
            # next = perm4[b % 4, a]: fetch b at offset 5, decide one of 4 classes, then
            # a 64-entry lookup. Learnable in a short budget while still requiring the
            # long-range fetch, so a depth gradient survives instead of collapsing.
            perm4 = torch.stack([torch.randperm(active, generator=g) for _ in range(4)])
            A = a.expand(active, active)
            B = b.expand(active, active)
            self.table = perm4[(B % 4), A]
        elif table_kind == "sum_perm":
            # one 64-entry lookup over a modular sum: learnable in the budget while
            # still requiring the offset-5 fetch, so a depth gradient survives
            self.table = perm[(a + b) % active]
        else:
            raise ValueError(table_kind)

    def stream(self, n_seqs: int, seq_len: int, seed: int):
        """Returns ids [n, seq_len+1] and hard [n, seq_len] (1 = noisy target)."""
        g = torch.Generator().manual_seed(seed)
        n = n_seqs
        ids = torch.zeros(n, seq_len + 1, dtype=torch.long)
        hard = torch.zeros(n, seq_len, dtype=torch.long)
        ids[:, 0] = torch.randint(0, self.active, (n,), generator=g)
        o1, o5 = self.offsets
        for t in range(1, seq_len + 1):
            prev1 = ids[:, t - o1]
            prev5 = ids[:, max(0, t - o5)]
            nxt = self.table[prev5, prev1]
            noise_mask = torch.rand(n, generator=g) < self.noise
            if noise_mask.any():
                rnd = torch.randint(0, self.active, (n,), generator=g)
                nxt = torch.where(noise_mask, rnd, nxt)
            ids[:, t] = nxt
            hard[:, t - 1] = noise_mask.long()
        # tokens never leave the active set; the rest of the vocab is unused.
        return ids, hard

    def batch(self, n_seqs: int, seq_len: int, seed: int):
        ids, hard = self.stream(n_seqs, seq_len, seed)
        return ids[:, :seq_len], ids[:, 1:], hard


def make_splits(cfg: dict):
    lang = SyntheticLanguage(
        vocab=cfg.get("vocab", 1024),
        active=cfg.get("active", 256),
        noise=cfg.get("noise", 0.05),
        offsets=tuple(cfg.get("offsets", (1, 5))),
        table_kind=cfg.get("table_kind", "arbitrary"),
    )
    seq = cfg.get("seq_len", 64)
    train_ids, _ = lang.stream(cfg.get("train_seqs", 512), seq, cfg.get("data_seed", 7))
    val_ids, val_hard = lang.stream(cfg.get("val_seqs", 96), seq, cfg.get("data_seed", 7) + 1)
    return lang, (train_ids[:, :-1], train_ids[:, 1:]), (val_ids[:, :-1], val_ids[:, 1:], val_hard)


def sample_batch(train, batch: int, seq_len: int, generator, lang=None):
    """Draw a batch.

    With `lang`, sequences are generated FRESH every step from a moving seed. This
    is not cosmetic: with a fixed pool of 512 sequences the proxy memorised the
    pool (train CE 0.16, validation CE 5.05 nats, i.e. worse than uniform over the
    used alphabet) and the exit curves measured memorisation, not prediction. The
    fixed pool is kept only for validation, where repeatability is wanted.
    """
    if lang is not None:
        seed = int(torch.randint(0, 2 ** 31 - 1, (1,), generator=generator))
        ids, _ = lang.stream(batch, seq_len + 1, seed)
        return ids[:, :seq_len], ids[:, 1:seq_len + 1]
    ids_all, tgt_all = train
    n = ids_all.shape[0]
    idx = torch.randint(0, n, (batch,), generator=generator)
    ids = ids_all[idx][:, :seq_len]
    tgt = tgt_all[idx][:, :seq_len]
    return ids, tgt
