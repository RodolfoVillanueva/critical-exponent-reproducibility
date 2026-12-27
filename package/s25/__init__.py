# -*- coding: utf-8 -*-
"""Optional standalone reproducibility module for Supplement Section S25.1.

Covers initialization sensitivity and multi-start robustness of the fixed-Tc MAP
operator over the 2,254 synthetic control rows and 42 experimental fits,
counterfactual row 1975, branch characterization, synthetic truth recovery,
Table S19 / claims C1-C6 sensitivity, exact adversarial envelope, and
numerical contrast against archived reference results.
"""

__all__ = [
    "PREREGISTERED_PROTOCOL_SHA256",
    "PREREGISTERED_PROTOCOL_BYTES",
    "S25_MODULE_VERSION",
]

S25_MODULE_VERSION = "1.0"
PREREGISTERED_PROTOCOL_SHA256 = "fec1d5c7f408a86bc2f2fdd5fb797d20546c6a4f3841cf809c5e8014dda56de8"
PREREGISTERED_PROTOCOL_BYTES = 10079
