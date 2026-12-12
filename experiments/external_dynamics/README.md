# External Dynamic Evaluation

Independent closed-loop evaluation harnesses using external process simulators (**NeqSim 3.30.0** and **DWSIM 10.3.0**) in isolated child processes.

| Key | Simulator | Process | Shape |
|---|---|---|---|
| `neqsim` | NeqSim 3.30.0 | Two-Stage HP/LP Oil-Gas Separation + LP Heater | 5 CV × 5 MV |
| `dwsim` | DWSIM 10.3.0 | Pressurized Catalytic Methanol-Carbonylation CSTR | 5 CV × 3 MV |

```bash
python -m experiments.external_dynamics.regress \
  --ckpt CHECKPOINT.pt \
  --anchors experiments/external_dynamics/anchors.json \
  --out report.json

pytest tests/test_external_dynamics_isolation.py
```

By default, every selected plant must have a matching, audited entry in the
frozen cache. A missing or mismatched entry stops the run. Check the simulator
and its initial state before generating new references. To preserve the old
benchmark, choose a new path:

```bash
python -m experiments.external_dynamics.regress \
  --plants dwsim --refresh-anchors --anchors dwsim-new.json \
  --out dwsim-reference-audit.json
```

Only a strict pass across all selected plants and models replaces the cache
atomically. Failed comparisons and safety waivers leave it unchanged. Reports
identify the source per plant in Markdown and in JSON (`used_cached_anchors`).
Recomputed references do not establish reproduction of a historical result.

Omitting checkpoints runs the reference audit only. Model labels must be unique.
`hold`, `static_mpc`, `oracle` and the suffix `_blind` are reserved.
`--include-blind` adds an unpaired run for every checkpoint and gates both modes.

`--compare` requires a baseline for every selected plant and mode with a matching
manifest. Use `--compare-label NAME` to select an exact baseline and, in blind
mode, its `NAME_blind` counterpart. Without a label, the CLI tries the same
model name, then `aio1`, then a unique remaining paired model. The blind
comparison uses that model's `_blind` counterpart.

The 100-point reference selects the lowest realized loss after each episode
across privileged MPC candidates, StaticMPC and Hold. The individual controllers
act causally. The selection uses complete episode results.

`verdict.passed` always records the strict result. In diagnostic mode,
`--allow-unsafe` exempts only the 100% safety check from the exit code
(`verdict.exit_ok`). A safety regression against a baseline still fails.
