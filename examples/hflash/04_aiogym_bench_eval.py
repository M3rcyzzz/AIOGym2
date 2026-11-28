"""Example 04: End-to-end AIOGym-Bench H5 evaluation with Hold, SIMC-PI, Static-MPC, and Oracle-Anchor."""
from __future__ import annotations

import hflash


def main() -> None:
    suite = "synth-12x5"
    steps = 80
    batches = hflash.build_suite_batches(suite, n_units=4, n_windows=1, seed=501_001)

    # Compute causal 0-point (Hold) and 100-point (Oracle-Anchor) anchors
    # Note: auto-horizon automatically covers long transport dead times on synth-12x5 (dmax=128).
    refs = hflash.compute_frozen_oracle_anchor(
        batches,
        steps=steps,
        oracle_cfg=dict(horizon=16, iters=3, every=4),
        exact_cfg=dict(horizon=60),
        include_hold=True,
        suite_name=suite,
    )
    scale = hflash.FrozenScale.from_refs_dict(refs)
    runner = hflash.PublicRunner()

    controllers = [
        ("Hold", hflash.Hold()),
        ("SIMC-PI", hflash.SIMCPI.from_batch(batches[0])),
        ("Static-MPC", hflash.StaticMPC.from_batch(batches[0])),
        ("Adaptive-MPC", hflash.AdaptiveMPC.from_batch(batches[0])),
    ]

    print(f"AIOGym-Bench H5 quick scorecard ({suite}, n={batches[0].n}, steps={steps}):")
    print(f"{'Controller':14s} | {'Score':>7s} | {'Worst10':>8s} | {'Safe%':>6s} | {'InSpec%':>7s} | {'MeanLoss':>9s}")
    print("-" * 68)
    for name, ctl in controllers:
        res = runner.run(batches, ctl, steps=steps)
        card = scale.scorecard(
            res.unit_losses,
            safe_pct=res.safe_pct,
            in_spec_pct=res.in_spec_pct,
            controller=name,
            privileged=res.privileged,
            official=False,
        )
        print(
            f"{name:14s} | {card['aiogym_score']:7.2f} | {card['worst10']:8.2f} | "
            f"{card['safe_pct']:6.1f} | {card['in_spec_pct']:7.1f} | {card['mean_loss']:9.4f}"
        )

    oracle_card = scale.scorecard(
        refs["oracle_losses"],
        safe_pct=refs["oracle_safe_pct"],
        in_spec_pct=refs["oracle_in_spec_pct"],
        controller="Oracle-Anchor",
        privileged=True,
        official=False,
    )
    print(
        f"{'Oracle-Anchor':14s} | {oracle_card['aiogym_score']:7.2f} | {oracle_card['worst10']:8.2f} | "
        f"{oracle_card['safe_pct']:6.1f} | {oracle_card['in_spec_pct']:7.1f} | {oracle_card['mean_loss']:9.4f}"
    )


if __name__ == "__main__":
    main()
