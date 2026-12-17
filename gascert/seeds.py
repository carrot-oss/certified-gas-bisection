"""All seed derivations.

Legacy derivations (used by the submitted manuscript) are reproduced exactly so that
the experiments run on the *same graph instances*. New experiments derive their streams with
``derive(tag, *ints)``, a stable hash that does not depend on Python's hash
randomisation.
"""
import hashlib

from .config import MASTER_SEED

_MOD = 2**31 - 1


def graph_seed(n, s, master=MASTER_SEED):
    """Graph (topology + weights) of sample s at size n. [legacy, all experiments]"""
    return master * 1_000_000 + n * 1_000 + s


def sim_seed(n, s, q, master=MASTER_SEED):
    """Aer measurement seed of query q of run (n, s). [legacy, main/BBHT]"""
    return (graph_seed(n, s, master) * 1009 + q * 7919) % _MOD


def bbht_seed(n, s):
    """BBHT's private stream for drawing j. [legacy]"""
    return (graph_seed(n, s) * 7919 + 104729) % _MOD


def derive(tag, *parts):
    """Stable 31-bit seed for a new stream, e.g. derive('E5', arm_id, n, s, q).

    The tags are fixed strings that name the experiments by their numbering during the study,
    which is one higher than the folder names (tag 'E5' is folder E4_baselines, 'E6' is
    E5_robustness, 'E7A'/'E7B' are E6_calibration, 'E8B' is E7_noise). They are part of the
    random streams that produced the published results and must not be renamed."""
    msg = ':'.join([str(MASTER_SEED), str(tag)] + [str(p) for p in parts]).encode()
    return int.from_bytes(hashlib.sha256(msg).digest()[:8], 'big') % _MOD
