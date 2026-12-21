# Hflash Architecture & Governance Adoption Matrix

Tracks the shared contracts introduced under `#522` across every consumer so residual gaps stay visible after individual issues close.

| Capability / Contract | Canonical Source | Consumers Aligned | Verification |
|---|---|---|---|
| **Versioned Obs Profiles (`v1`/`v2`/`v3`) & fail-loud capabilities (`#520`)** | `hflash.protocol.obs` (`OBS_PROFILES`, `require_obs_capabilities`) | `observe()`, `SinglePlantEnv`, `VecEnv`, `FlatObsWrapper`, `PublicRunner`, `PrivilegedRunner`, `CompiledTask` | `tests_hflash/test_prior_and_envs.py`, `tests_hflash/test_compose_and_continuation.py` |
| **Strict Mixture Validation & Family-Agnostic Mechanism Funnel (`#521`, `#530`)** | `hflash.plants.prior` (`validate_mixture`, `summarize_mechanism_funnel`, `summarize_step_mechanism_funnel`) | `prior.build()`, `attach_supply_cap()`, `compile_batch()`, `aio.m4.hflash_arena` | `test_issue_521_*`, `test_530_*` |
| **Unit-Preserving Continuation & Frozen Replay-Only Separation (`#523`)** | `ProcessBatch.continuable`, `select_units()`, `next_window()`, `next_mech_window()` | `prior.next_window()`, `mech_builder.next_mech_window()`, `VecEnv.resume_next_window()`, `freeze_at()`, `thaw_pack()`, `thaw_mech()` | `test_523_*` |
| **External `plant_registry` Resolution & Explicit Pack Backend (`#526`)** | `hflash.plants.registry.resolve_plants()` | `thaw_pack()` (`pack_v1` & `mech_builder`), `thaw_mech()`, `load_task()` | `test_526_*` (both backends + fresh subprocess) |
| **Immutable Executable Task Contract (`#527`)** | `hflash.compose` (`CompiledTask`, `compile_task`, `load_task`) | `job.run()` (`PublicRunner`/`PrivilegedRunner`), `job.make_vec()`, `job.make()`, `job.freeze()` / `load_task()` | `test_527_*` (`v1`/`v3`, mech, multi-window guard, legacy bare packs) |
| **Logical `(nd, nq)` Disturbance Capacity vs Visibility (`#528`)** | `hflash.plants.prior.parse_dims()`, `draw_roots()`, `compile_batch()` | `prior.build()`, `compile_batch()`, `compile_task()` | `test_528_*` |
| **Unified Window Scoring (`actual` vs settled `official`, `#531`)** | `hflash.bench.loss.WindowScoreAccumulator` | `PublicRunner`, `PrivilegedRunner`, `StudioSession` (Control Room), `run_arena()` (Arena) | `test_531_*` |
| **Single-Source Catalog, Semantic Impact Diff & Read-Only PR Preview (`#532`, `#536`)** | `hflash.compose` (`catalog_snapshot` v2.0, `CATALOG_FIELD_OWNERSHIP`, `diff_catalog_snapshots`, `format_impact_report`), `scripts/hflash_catalog_sync.py`, `.github/workflows/hflash-catalog-impact.yml` | `hflash.studio.catalog.build_catalog_payload()`, `docs/hflash.{md,zh-CN.md,ja.md}`, `docs/aiogym-bench.{md,zh-CN.md,ja.md}`, outer AIO release checklists (`--with-aio-consumers`) | `test_532_*`, `test_536_*`, `python scripts/hflash_catalog_sync.py --check`, read-only PR impact workflow |

## Notes on Remaining Scope Boundaries
- Legacy bare `ProcessBatch` callers (`PublicRunner().run(b, ctl)`, `hflash.make_vec(b)`) retain backward-compatible defaults (`obs_version="v3"`, `units="normalized"`, `horizon=720`), while honoring `batch.meta["unpaired"]` and explicitly disclosing `legacy_bare_pack=True` + `unknown_fields` under `load_task()`.
- `cascade-2rate` remains metadata-only under the standard `PublicRunner`; true multi-rate cascade execution requires a new versioned task schedule rather than modifying legacy scores.
- `mech-dev` remains pinned to its historical 18 mechanistic families (out of 34 registered training plants) so frozen benchmark denominators never drift.
