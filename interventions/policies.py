"""Token-start masks with mandatory boundaries at document starts."""

import hashlib
import numpy as np


def forced_starts(document_ids, valid):
    ids, valid = np.asarray(document_ids), np.asarray(valid, dtype=bool)
    if ids.shape != valid.shape or valid.ndim != 2:
        raise ValueError("Require matching [batch,length] IDs/valid mask")
    starts = valid.copy()
    starts[:, 1:] &= (~valid[:, :-1]) | (ids[:, 1:] != ids[:, :-1])
    return starts


def bernoulli(document_ids, valid, sample_ids, seed, rate):
    valid = np.asarray(valid, dtype=bool)
    starts = forced_starts(document_ids, valid)
    if (
        len(sample_ids) != len(valid)
        or len(set(sample_ids)) != len(sample_ids)
        or not 0 <= rate <= 1
    ):
        raise ValueError("Unique stable sample IDs and valid rate required")
    boundaries = np.empty(valid.shape, dtype=bool)
    for row, sample_id in enumerate(sample_ids):
        s = int.from_bytes(hashlib.sha256(f"{seed}|{sample_id}".encode()).digest()[:8], "little")
        rng = np.random.Generator(np.random.PCG64(s))
        boundaries[row] = rng.random(valid.shape[1]) < rate
    return (boundaries | starts) & valid


def fixed_four(document_ids, valid):
    valid = np.asarray(valid, dtype=bool)
    starts = forced_starts(document_ids, valid)
    boundaries = np.zeros_like(valid)
    for row in range(len(valid)):
        offset = 0
        for token in range(valid.shape[1]):
            if not valid[row, token]:
                continue
            if starts[row, token]:
                offset = 0
            boundaries[row, token] = offset % 4 == 0
            offset += 1
    return boundaries


def own_passthrough(own, document_ids, valid):
    own, valid = np.asarray(own, dtype=bool), np.asarray(valid, dtype=bool)
    if own.shape != valid.shape or np.any(own & ~valid):
        raise ValueError("Invalid own mask")
    forced = forced_starts(document_ids, valid)
    if np.any(forced & ~own):
        raise ValueError("Own path omitted forced start")
    return own.copy()
