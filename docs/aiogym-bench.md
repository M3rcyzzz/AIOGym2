# AIOGym-Bench H5: Objective, Frozen, Zero-Leakage Process Control Benchmark

**English** | [简体中文](aiogym-bench.zh-CN.md) | [日本語](aiogym-bench.ja.md)

`AIOGym-Bench H5` is the built-in evaluation standard of `hflash`. It exists for one goal: **evaluating every process controller—classical PID, industrial MPC, reinforcement learning, or pretrained end-to-end neural policies—on one fair, tamper-proof, interpretable scale.**

Historical benchmark pitfalls (moving scales, per-segment resets that hide divergence, zeroed-out losses after blowups, or clairvoyant future-peeking bounds leaking into the 0–100 score) are eliminated by construction in H5.

---

## 1. Scoring Formula

Each unit `i` runs continuously across all evaluation windows on the exact same frozen problem, event sequence, and noise realization (**universal own-stay**: units are never reset to steady state between windows unless they failed or tripped).

The per-step control loss uses a Huber objective robust to large outliers, **averaged over the number of active controlled/zone rows $N_{\text{row}} = \sum_r (\text{trk}_r + \text{zon}_r)$** so 12×5, 24×10, and 48×20 plants share a consistent loss scale:
- Tracked CV error is quadratic within 3 bands and linear beyond 3 bands;
- Zone constraint violations carry a 10× weight;
- MV move penalties carry a 0.001 weight (suppressing gratuitous chatter);
- The sum is divided by $N_{\text{row}}$;
- **Any numerical blowup, safety interlock `trip`, or `NaN`/`Inf` action immediately latches failure and charges `L_FAIL = 500.0` for every remaining step in that window**, closing the "blow up and get low loss" loophole.

Denote unit `i`'s multi-window mean loss as $J_i(\pi)$, anchored against two permanently frozen causal references:
- **0-point anchor $J_i^{(0)}$**: zero-move `Hold` baseline;
- **100-point anchor $J_i^{(100)}$**: strictly causal privileged `Oracle-Anchor`.

Per-unit raw recovery score:

$$s_i(\pi) = 100 \times \frac{J_i^{(0)} - J_i(\pi)}{\max\big(J_i^{(0)} - J_i^{(100)},\; \tau_{\text{floor}}\big)}$$

where $\tau_{\text{floor}} = 0.1 \times \operatorname{median}_j\big(J_j^{(0)} - J_j^{(100)}\big)$ guards against near-zero denominators on calm units.

To prevent a single catastrophic unit from distorting the overall mean to negative thousands while never hiding tail failures:
- Overall score applies a $C^1$ smooth negative floor: $\tilde{s}_i = -100 \tanh(-s_i / 100)$ for $s_i < 0$, while positive scores remain exact and **uncapped above 100**;
- **`worst10`** averages the worst 10% of units using **untruncated raw $s_i$**, exposing tail blowups immediately.

---

## 2. Four Reference Controller Tiers

All public baselines run strictly inside the hard-isolated `PublicRunner` (`reset(spec)` + `act(obs)` only; zero access to `ProcessBatch`, `SimState`, or post-commissioning parameters):

| Tier | Controller | Role | Information Boundary |
|---|---|---|---|
| **0-Point Floor** | `Hold` | Zero MV moves | Zero info; strict public interface |
| **Basic Industrial** | `SIMCPI` | One-shot commissioned Skogestad SIMC-PI with 1st-order filter, bad-quality/analyzer-hold anti-windup, RGA detuning, and public DV feedforward | Single `t=0` commissioning step response; never retuned; safely outputs zero when `unpaired=True` |
| **Standard Industrial** | `StaticMPC` | Commissioning-model DMC with public offset-free disturbance observer and soft zone-constrained QP | 100% zero leakage. Paired with two pure public-obs baselines: `StepTestMPC` (GBN step test → FIR ID → DMC) and `AdaptiveMPC` (forgetting-factor RLS-DMC for drift) |
| **100-Point Anchor** | `Oracle-Anchor` | Computed once per suite and permanently frozen: per-unit best across strictly causal `OracleNMPC`, tight/damped `ExactLinearNow`, `StaticMPC`, and `SIMCPI` (audited by `audit_suite_anchors` so no public baseline beats 100) | Knows current exact equations & true state only—**never future events, future faults, or noise**. Non-causal `ClairvoyantBound` is strictly offline diagnostic and forbidden from the 0–100 scale |

---

## 3. Reading a Scorecard: 4 Primary Metrics + 1 Raw-Loss Anchor

Every evaluation emits strict RFC-8259 JSON (rejecting `NaN` / `Infinity`) anchored on 5 numbers:

1. **`aiogym_score`**: Mean of shaped unit scores $\tilde{s}_i$ (0 = `Hold`, 100 = frozen causal `Oracle-Anchor`, uncapped > 100).
2. **`worst10`**: Mean of the worst 10% of units using **untruncated raw $s_i$**.
3. **`safe_pct`**: Percentage of unit-windows with zero numerical failure and zero safety trips (`compliant` is `true` iff `safe_pct == 100.0`).
4. **`in_spec_pct`**: Percentage of active CV-steps whose true value stays inside allowed band/zone limits.
5. **`mean_loss`** *(anti-inflation raw anchor)*: Raw mean Huber control loss. On integrating or unstable plants where `Hold` drifts far away, recovery % alone can look deceptively high; `mean_loss` immediately reveals true physical tightness.

Diagnostics also include interquartile mean (`iqm`), paired bootstrap 95% CI (`ci95`), `% worse than Hold` (`worse_pct`), and slices (`self_regulating`, `integrating_unstable`, `pre_event`, `post_event`).

---

## 4. Seven Automated Anti-Cheat Conformance Gates (`hflash.conform()`)

Run `python -m hflash.bench check` (or `hflash.conform()` in Python) to execute all 7 hard gates in < 1 second:

1. **`pack_sha256_integrity`**: Verifies frozen pack SHA-256 digests, rejects 1-byte tampering, and stamps unfrozen runs `official = false`.
2. **`frozen_rollout_determinism`**: Freezing and thawing both linear and mechanistic packs twice yields bit-for-bit identical rollouts.
3. **`no_hidden_state_in_obs`**: Randomly scrambling all 30 non-public `SimState` tensors leaves both normalized and physical `Obs` bit-identical.
4. **`overlimit_action_equals_clipped`**: Issuing 7× over-slew actions produces bit-identical MV moves and losses as clipped 1× actions.
5. **`nan_inf_action_fail_and_lfail`**: Any `NaN`/`+Inf`/`-Inf` action immediately latches `fail` and charges `L_FAIL = 500.0` without corrupting sibling units.
6. **`stock_mass_conservation`**: Moving a valve in a conserving vessel chain shifts only its two adjacent vessels with opposite signs and total holdup error $< 10^{-5}$.
7. **`static_mpc_zero_leakage`**: Verifies `StaticMPC` holds zero references to `ProcessBatch`/`SimState` and outputs bit-identical actions on identical `Obs` even after scrambling post-event valve curves, nonlinearities, stems, and true disturbances.

---

## 5. Ten Official Evaluation Suites

| Suite | Track | Dims | Units × Windows | Description |
|---|---|---|---:|---|
| `synth-12x5` | Synthetic MIMO | 12×5 | 64 × 8 | Standard slot-permuted MIMO suite |
| `synth-24x10` | Synthetic MIMO | 24×10 | 64 × 8 | Industrial-scale coupled MIMO with zone CVs & spare MVs |
| `synth-48x20` | Synthetic MIMO | 48×20 | 32 × 8 | Plantwide 48×20 dense-constraint MIMO suite |
| `mech-dev` | Training · Mech | 12×5 | 72 × 8 | 18 mechanistic training scenes (first-principles ODE/DAE plants) |
| `mech-heldout` | Evaluation · Mech | 12×5 | 56 × 8 | 14 MIT-licensed mechanistic evaluation scenes (never used in training) |
| `mech-industrial` | Evaluation · Mech | 48×20 | 48 × 8 | 6 attributed mechanistic evaluation scenes (TEP/TEP9, VAM, GasLib, Refrig, Badgwell; never used in training) |
| `shift-12x5` | Stress | 12×5 | 64 × 8 | Permanent process drift & grade transitions (tests online adaptation) |
| `fault-12x5` | Stress | 12×5 | 64 × 8 | Concurrent multi-fault stress (`FaultSpec`) |
| `unpaired-12x5` | Ablation | 12×5 | 64 × 8 | Blind-pairing view of `synth-12x5` (**excluded from overall mean** to avoid double counting) |
| `cascade-2rate` | Multi-Rate | 12×5 | 32 × 6 | Two-rate slow/fast cascade & dynamic limit narrowing |

> **Legacy H4 Archives**: `hflash.bench.read_legacy_h4()` provides a read-only parser explicitly stamped `compatible_with_h5 = false`. Never compare legacy H4 scores directly against H5.

---

## 6. CLI Quickstart & Custom Controller Plugin

```bash
# List all 10 official suites
python -m hflash.bench list

# Run all 7 anti-cheat conformance gates (< 1 s)
python -m hflash.bench check

# Evaluate a built-in baseline
python -m hflash.bench eval --suite synth-12x5 --ctl static_mpc --n 8 --windows 1 --steps 120

# Evaluate any external controller via MODULE:FACTORY plugin
python -m hflash.bench eval --suite synth-12x5 --ctl my_pkg.my_adapter:policy --arg /path/to/best.pt

# Audit a frozen pack + manifest + reference anchor file
python -m hflash.bench audit --suite synth-12x5 --pack synth.npz --manifest manifest.json --refs refs.json
```

Any external controller simply implements the minimal public protocol:
- `reset(spec: PublicSpec) -> None`
- `act(obs: Obs) -> Tensor` (action vector in `[-1, 1]`; optional `resume(spec)` and `restart(failed_mask)`)

and plugs directly into `--ctl my_pkg.my_mod:make_controller --arg <optional_arg>`.
