# External Dynamics Diagnostic & Progression Notes

Strictly held-out empirical findings on **NeqSim 3.30.0** (5×5 Two-Stage Oil-Gas Separation) and **DWSIM 10.3.0** (5×3 Pressurized Catalytic CSTR). None of these plants, equations, or episodes may enter any training pool.

## 1. Root Cause #1 (Fixed in `c89b113`): DeltaNet Disturbance-Confounding Sign Flip

- **Symptom (Stage 10 `r510`, unmodified `aio/seqnet.py`)**:
  - **DWSIM `ep2_feed_P_surge`**: Overpressure trip (`Reactor_P = 35.538 > 35.5 bar`, `L_FAIL = 500`, 6-ep mean loss `63.672`). At `k=16` the model initially closed `V-01` correctly (`-0.513`), then during `k=17..20` fast weights flipped negative (`E_sum[W, V1]: +0.050 -> -1.183`, `E_lev[P, V2] -> -1.845`), driving `V-01` open and `V-02` closed until tripping.
  - **NeqSim `ep1_wellhead_surge`**: At `k=16` the model opened `HP_gas_v` correctly (`+0.614`), then `k=18..20` `E_imp[0,0]` collapsed `+0.919 -> -0.656` and `E_lev[0,0]` to `-1.071`, staying negative for 76 consecutive steps (`dec=0.996`) and paralyzing `HP_gas_v` at 54–59%.
- **Cause**:
  1. Cold-start variance singularity (`k_var, v_var = 0`, EMA `0.01`) caused the first step after quiet operation to produce `|kn|, |vn| -> 10.0`.
  2. Linear innovation clamp `err = (vn - v_hat).clamp(-10, 10)` maximized fast-weight corruption on unmeasured disturbance spikes.
  3. `_update_rel_core` discarded `link` and `mv[..., SIGN]`, allowing commissioned definite-sign loops to flip DC sign.
- **Fix (`cauchy20_dc`, landed in `c89b113`)**:
  - `kn_eff = 3.0 * tanh(kn / 3.0)` (smooth odd bound on cold-start regressor spikes);
  - Redescending Cauchy innovation `err = raw_err / (1 + (0.5 * raw_err)^2)`;
  - Exact DC steady-gain half-space projection on `E_imp` (`sum(E_imp) * sgn >= 0`, preserving delayed RHP inverse response at any dead time) + steady sign guard on `E_lev` for commissioned definite-sign loops (`link > 0.5 & |SIGN| > 0.5`).
- **Ablation Evidence (`baolong` RTX 4090 CUDA `aio/sim` n=64 + `hflash` 7D n=32/48, plus external NeqSim/DWSIM)**:
  - `cauchy20_rhp` (leaving fast taps `0..1` unconstrained) **still tripped DWSIM `ep2`** (`54.005`, `safe=83.3%`).
  - `cauchy20_dc` eliminated all trips zero-shot on Stage 10 `r510` (DWSIM `63.672 -> 7.403`, `100%` safe, `70.7%` in-spec; NeqSim `5.099 -> 4.193`, `65.9%` in-spec, `0.0%` viol) AND improved internal `hflash` 7D (`48.69 -> 46.90` on Stage 10; `46.53 -> 44.66` on Stage 11 `r40`, best on `aio/sim told/blind`, `gain_reversal`, `periodic_dist`, `grade_transition`).

## 2. Residual Issues Exposed on Stage 10 + `cauchy20_dc` (and Stage 12A Resolution)

Even with `cauchy20_dc`, Stage 10 `r510` showed two structural training-distribution limitations:
1. **DWSIM `ep2_feed_P_surge` residual `28.893` loss**: On unpaired cross-coupling `(Reactor_P, V-01)` (not guarded by `link`), slow valve baseline `u_ema` (`0.985` EMA) kept `u_dev < 0` during the sustained `+4 bar` unmeasured feed pressure surge while `P` crept upward, drifting `E_lev[P, V1]` to `-0.811` and pulling `V-01` back toward 50%.
2. **NeqSim `ep1`/`ep6` steady-state under-integration**: Model left 1–3 band residual static offset under large sustained wellhead upsets (`ep1: 4.017`, `ep6: 9.502`), while Stage 11 `r40` (BPTT on synthetic `hflash` without `mech-dev`) regressed on NeqSim (`4.193 -> 7.074`, `ep5: 1.215 -> 11.336`).

### Stage 12A (`sq-nodiff-12a/eval/outer_r7.pt`) Breakthrough Verification
After switching to the zero-diff Online DAgger + `step_load_shock` + `mech-dev` mainline (only round 7 / ~470k samples):
- **DWSIM 10.3.0 (5×3)**: `7.403 -> 2.140` (**-71.1%**, `82.2%` in-spec, **`0.0%` violation**, `100%` safe, **`90.8%` of 静态模型MPC**, beats 自整定PID `4.048` by **-47.1%**). `ep2_feed_P_surge` collapsed from `361.9 [TRIP] -> 28.893 -> 2.815` (`76.9%` in-spec, `0.0%` viol)!
- **NeqSim 3.30.0 (5×5)**: `4.193 -> 2.575` (**-38.6%**, `79.4%` in-spec, `0.1%` viol, `100%` safe, **`93.8%` of 静态模型MPC**, beats 自整定PID `3.730` by **-31.0%**). `ep1_wellhead_surge` dropped `4.017 -> 1.490` (`82.4%` in-spec), `ep3: 1.991 -> 0.483` (`95.3%` in-spec), `ep5: 1.215 -> 0.869` (`93.9%` in-spec)!

## 3. Next Diagnostic Signals for Stage 12B (Black-Box Asymmetric PPO / GRPO)

- **Valve reversal chatter**: `stage12a_r7` reversal rate rose to `44.3%` on DWSIM (vs `15.9%` 自整定PID, `33.9%` 静态模型MPC) and `35.8%` on NeqSim (vs `30.7%` 静态模型MPC). Adding smooth / reversal penalty in Stage 12B RL should trim chatter while preserving tracking.
- **Remaining gap to 静态模型MPC (`1.416` NeqSim / `1.018` DWSIM)**: Concentrated in simultaneous integrating level-shift + load slug (`NeqSim ep4: 4.879`, `ep6: 5.567`) and combined exothermic kinetic upset (`DWSIM ep3: 3.130`).
