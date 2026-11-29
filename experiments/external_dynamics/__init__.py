"""Authoritative held-out external dynamic regression suite (NeqSim 3.30.0 & DWSIM 10.3.0).

STRICT ISOLATION CONTRACT:
This package is an external black-box validation & regression harness ONLY.
No module under `aio/` or `hflash/` may ever import from `experiments.external_dynamics`,
`neqsim`, or `dwsim` (enforced by `tests/test_external_dynamics_isolation.py`).
"""
