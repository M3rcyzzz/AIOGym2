# AIOGym Bench H5 process control benchmark

**English** | [简体中文](aiogym-bench.zh-CN.md) | [日本語](aiogym-bench.ja.md)

`AIOGym Bench` is the built-in evaluation suite of `hflash` for comparing classical PID, industrial MPC, reinforcement learning, and pretrained neural controllers under identical scenarios, disturbances, and noise realizations.

---

## 1. Scoring Formula

Each unit `i` runs continuously across all evaluation windows on the exact same frozen problem, event sequence, and noise realization (**universal own-stay**: units are never reset to steady state between windows unless they failed or tripped).

The per-step control loss uses a Huber objective robust to large outliers, **averaged over the number of active controlled/zone rows $N_{\text{row}} = \sum_r (\text{trk}_r + \text{zon}_r)$** so 12×5, 24×10, and 48×20 plants share a consistent loss scale:
- The Huber threshold for tracking is 3 bands on resting rows and `3 + max(-alo, ahi)` elsewhere.
- Zone constraint violations carry a 10× weight;
- MV move penalties carry a 0.001 weight (suppressing gratuitous chatter);
- The sum is divided by $N_{\text{row}}$;
- **Any numerical blowup, safety interlock `trip`, or `NaN`/`Inf` action immediately latches failure and charges `L_FAIL = 500.0` for every remaining step in that window**.

Denote unit `i`'s multi-window mean loss as $J_i(\pi)$, anchored against two permanently frozen causal references:
- **0-point anchor $J_i^{(0)}$**: zero-move `Hold` baseline;
- **100-point anchor $J_i^{(100)}$**: strictly causal privileged `Oracle-Anchor`.

Per-unit raw recovery score:

$$s_i(\pi) = 100 \times \frac{J_i^{(0)} - J_i(\pi)}{\max\big(J_i^{(0)} - J_i^{(100)},\; \tau_{\text{floor}}\big)}$$

where $\tau_{\text{floor}} = \max(10^{-9}, 0.1 \times \operatorname{median}_j(J_j^{(0)} - J_j^{(100)}))$ guards against near-zero denominators on calm units.

To prevent a single catastrophic unit from distorting the overall mean to negative thousands while never hiding tail failures:
- Overall score applies a $C^1$ smooth negative floor: $\tilde{s}_i = -100 \tanh(-s_i / 100)$ for $s_i < 0$, while positive scores remain exact and **uncapped above 100**;
- **`worst10`** averages the worst 10% of units using **untruncated raw $s_i$**, exposing tail blowups immediately.

---

## 2. Reference controllers

During a rollout, `PublicRunner` passes only `PublicSpec` and `Obs` to public controllers. Commissioning can use the initial process model.

| Tier | Controller | Role | Information Boundary |
|---|---|---|---|
| **0-Point Floor** | `Hold` | Zero MV moves | Zero info; strict public interface |
| Industrial references | `StaticMPC`, `AdaptiveMPC`, `StepTestMPC` | Fixed DMC, online adaptation and step-test identification | The first two start from a commissioning model. `StepTestMPC` identifies one from observations. |
| Privileged reference | `Oracle-Anchor` | Per-unit minimum loss across the candidates in `anchor_sources`, including current-state MPC variants and optionally `StaticMPC` and `Hold` | Individual controllers act causally. The best candidate per unit is selected after the rollout. |

---

## 3. Reading a Scorecard: 4 Primary Metrics + 1 Raw-Loss Anchor

Every evaluation emits strict RFC-8259 JSON (rejecting `NaN` / `Infinity`) anchored on 5 numbers:

1. **`aiogym_score`** averages the shaped scores. Hold scores 0. Oracle scores 100 on a unit only when the Hold–Oracle gap reaches the denominator floor. A higher score is possible.
2. **`worst10`**: Mean of the worst 10% of units using **untruncated raw $s_i$**.
3. **`safe_pct`**: Percentage of unit-windows with zero numerical failure and zero safety trips (`compliant` is `true` iff `safe_pct == 100.0`).
4. **`in_spec_pct`**: Percentage of active CV-steps whose true value stays inside allowed band/zone limits.
5. **`mean_loss`** averages per-unit losses. Only plants with a defined interlock can register a trip, so `safe_pct` measures simulation outcomes under each model’s checks.

Diagnostics also include interquartile mean (`iqm`), paired bootstrap 95% CI (`ci95`), `% worse than Hold` (`worse_pct`), and slices (`self_regulating`, `integrating_unstable`, `pre_event`, `post_event`).

---

## 4. Seven Automated Conformance Gates (`hflash.conform()`)

Run `python -m hflash.bench check` or `hflash.conform()` to execute the seven checks.

1. **`pack_sha256_integrity`**: Verifies frozen pack SHA-256 digests, rejects 1-byte tampering, and stamps unfrozen runs `official = false`.
2. **`frozen_rollout_determinism`**: Freezing and thawing both linear and mechanistic packs twice yields bit-for-bit identical rollouts.
3. **`no_hidden_state_in_obs`**: Randomly scrambling all 30 non-public `SimState` tensors leaves both normalized and physical `Obs` bit-identical.
4. **`overlimit_action_equals_clipped`**: Issuing 7× over-slew actions produces bit-identical MV moves and losses as clipped 1× actions.
5. **`nan_inf_action_fail_and_lfail`**: Any `NaN`/`+Inf`/`-Inf` action immediately latches `fail` and charges `L_FAIL = 500.0` without corrupting sibling units.
6. **`stock_mass_conservation`**: Moving a valve in a conserving vessel chain shifts only its two adjacent vessels with opposite signs and total holdup error $< 10^{-5}$.
7. **`static_mpc_zero_leakage`**: Verifies `StaticMPC` holds zero references to `ProcessBatch`/`SimState` and outputs bit-identical actions on identical `Obs` even after scrambling post-event valve curves, nonlinearities, stems, and true disturbances.

---

## 5. Registered suites

| Suite | Track | Dims | Units × Windows | Description |
|---|---|---|---:|---|
| `synth-12x5` | Synthetic MIMO | 12×5 | 64 × 8 | Standard slot-permuted MIMO suite |
| `synth-24x10` | Synthetic MIMO | 24×10 | 64 × 8 | Industrial-scale coupled MIMO with zone CVs & spare MVs |
| `synth-48x20` | Synthetic MIMO | 48×20 | 32 × 8 | Plantwide 48×20 dense-constraint MIMO suite |
| `mech-dev` | Training · Mech | 12×5 | 72 × 8 | 18 mechanistic training scenes (first-principles ODE/DAE plants) |
| `mech-heldout` | Evaluation · Mech | 12×5 | 56 × 8 | 14 MIT-licensed mechanistic evaluation scenes |
| `mech-industrial` | Evaluation · Mech | 48×20 | 48 × 8 | 6 attributed mechanistic evaluation scenes (TEP/TEP9, VAM, GasLib, Refrig, Badgwell) |
| `shift-12x5` | Stress | 12×5 | 64 × 8 | Permanent process drift & grade transitions |
| `fault-12x5` | Stress | 12×5 | 64 × 8 | Concurrent multi-fault stress (`FaultSpec`) |
| `unpaired-12x5` | Ablation | 12×5 | 64 × 8 | Blind-pairing view of `synth-12x5` (**excluded from overall mean** to avoid double counting) |
| `cascade-2rate` | Multi-rate metadata | 12×5 | 32 × 6 | Rate metadata (1:4) only. The standard runner does not schedule the tiers. |

`mech-dev` remains pinned to its fixed 18 families out of the 34 registered training mechanistic plants (the 16 `pretrain_suite` additions are excluded so historical suite membership never drifts). Evaluation labels describe registry assignments only. Check each run for data used in training and model selection. TEP and TEP9 share the same process model.

---

## 6. CLI Quickstart & Custom Controller Plugin

The suite registry declares only what each suite tests and leaderboard membership (`counts_in_overall`); official qualification is never hardcoded by suite name. Instead, the CLI derives `official=true` (`meta.audit_status="passed"`) strictly from auditing the supplied frozen pack, manifest, and references at the registered sizes and horizon (public controller, matching H5 metadata, pack `sha256`, `refs_sha256`, batch identity, and passing `suite_anchors` checks). Runs without frozen refs and manifest are marked `meta.audit_status="unaudited"`, and audited runs failing any gate (such as `suite_anchors_failed`) are marked `meta.audit_status="failed"`. Whenever `official=false`, the emitted scorecard preserves raw physical losses (`mean_loss`, `median_loss`, `p90_loss`, `per_unit_loss`) alongside `meta.anchor_gate` (including exact failing unit indices) and `meta.official_failure_reasons`, and multi-suite summaries retain per-suite breakdowns without altering the official overall denominator. This verifies consistency with the supplied manifest; its provenance must be checked separately. Reduced runs are diagnostic.

The `hflash-batch` digest covers scoring windows, holds, target ramps, signal routing, compiled wiring, and compiled plant equations. Use a fresh output directory to generate matching references. The legacy frozen-v1 8-track `.npz` pack archive (`hflash-batch-v2`) is archived historical reference only and is superseded by the single canonical `hflash-batch` benchmark anchored by `Hold`, per-unit `Static-MPC`, `Causal Oracle`, and `OmniPlan`.

```bash
# List all 10 official suites
python -m hflash.bench list

# Run the seven checks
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
