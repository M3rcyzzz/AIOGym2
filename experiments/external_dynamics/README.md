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
