# External Dynamic Regression Suite (NeqSim 3.30.0 + DWSIM 10.3.0)

Held-out, zero-leakage industrial dynamic regression benchmark for AIO neural APC checkpoints.

## Authority & Isolation Guarantees

1. **Zero training-set leakage**: Neither simulator, flowsheet, nor episode schedule is ever imported by `aio/`, `hflash/`, or `release/`. Enforced by AST gate in `tests/test_external_dynamics_isolation.py`.
2. **Process-isolated runtimes**: `regress.py` launches NeqSim (Java 21 JVM) and DWSIM (`.NET 10` CoreCLR) in separate child subprocesses (`worker.py`), eliminating native runtime teardown collisions.
3. **5-gate referee physics audit on every run**:
   - Steady-state hold drift `<= 0.05` bands over 60 steps;
   - Black-box step-test empirical signs 100% match configured `gain_sign`;
   - Non-zero paired controllability (`|S_pub[-1, pair[j], j]| >= 0.05`);
   - Nominal `(y0, u0)` strictly inside operating zone, trip, and MV limits;
   - Bit-exact `reset()` determinism (`max |diff| <= 1e-9` across repeated resets).
4. **Tamper-evident manifest & frozen reference anchors**: Every plant's physical configuration and full episode setpoint trajectories are hashed into `manifest_sha256`. Frozen anchors (`不动`, `自整定PID`, `静态模型MPC`) are reused **only** when `manifest_sha256` matches bit-for-bit.
5. **Hard regression gates**: Referee audit PASS, `safe_pct == 100.0%` (zero trips/crashes; trip latches `L_FAIL = 500.0`), strictly beats Hold, and non-regression check when `--compare` is provided.

## Plants

| Key | Simulator | Process | Shape | Episodes |
|---|---|---|---|---|
| `neqsim` | NeqSim 3.30.0 (SRK EOS, multiphase dynamic) | Two-Stage HP/LP Oil-Gas Separation + LP Heater | 5 CV × 5 MV | 6 × 180 steps (`dt = 5 s`) |
| `dwsim` | DWSIM 10.3.0 (native arm64 `.NET 10`, Pressure-Flow) | Pressurized Catalytic Methanol-Carbonylation CSTR (`CH3OH + CO -> CH3COOH`) | 5 CV × 3 MV (non-square: 3 tracked + 2 zone) | 6 × 150 steps (`dt = 3 s`) |

> **Note on DWSIM 10.3.0 dynamic distillation**: Audited on official `Tutorial 04` (Ethanol-Water) and `Tutorial 10` (Benzene-Toluene). Direct dynamic mode ignores `Specs['C']`/`Specs['R']`/reboiler duty; `ConvertToComplex()` drains the condenser drum to `0.0 m` at step 0 with zero reboiler sensitivity on `xB`/`lr`. Therefore DWSIM dynamic distillation is intentionally excluded until upstream DWSIM fixes column dynamics.

## Quick Usage

Set `AIOGYM_EXTVAL_DIR` if runtimes live outside `~/.cache/aiogym-extval`.

```bash
# 1. Refresh frozen reference anchors (Hold / 自整定PID / 静态模型MPC) and evaluate a checkpoint
~/.cache/aiogym-extval/venv/bin/python -m experiments.external_dynamics.regress \
  --ckpt ~/colab-runs/sq-pure-10/run/best.pt --label stage10-r510 \
  --refresh-anchors \
  --out experiments/external_dynamics/report_stage10.json

# 2. Fast regression check of a new checkpoint against frozen anchors & baseline (~90 s total)
~/.cache/aiogym-extval/venv/bin/python -m experiments.external_dynamics.regress \
  --ckpt ~/diloco-hub/sq-hflash-11/eval/outer_r27.pt --label stage11-r27 \
  --anchors experiments/external_dynamics/anchors.json \
  --compare experiments/external_dynamics/report_stage10.json \
  --out experiments/external_dynamics/report_stage11.json

# 3. CI unit tests (no JVM / .NET required)
pytest tests/test_external_dynamics_isolation.py
```
