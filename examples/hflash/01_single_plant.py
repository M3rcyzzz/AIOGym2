"""Example 01: Single-plant closed-loop interaction in physical engineering units."""
from __future__ import annotations

import numpy as np

import hflash


def main() -> None:
    # Create a single mechanistic Fluid Catalytic Cracking Unit in true physical units
    env = hflash.make("FCCU-v1", units="physical", seed=42, nseg=3)
    obs, info = env.reset()
    spec = info["spec"]
    print(f"Plant: FCCU-v1 | CVs={spec.ncv} {spec.row_names} | MVs={spec.nmv} {spec.mv_names} | dt={spec.dt:.1f}s")

    total_reward = 0.0
    for step_idx in range(15):
        # Simple proportional action on tracked error in normalized band units
        err = (obs["cv_target"] - obs["cv_value"]) / np.maximum(obs["cv_band"], 1e-6)
        action = np.clip(0.05 * (obs["pairing"].T @ err), -1.0, 1.0).astype(np.float32)
        obs, reward, terminated, truncated, step_info = env.step(action)
        total_reward += reward
        if terminated or truncated:
            break

    print(f"Finished {step_info['k']} steps | total_reward={total_reward:.3f} | last_loss={step_info['loss']:.4f}")


if __name__ == "__main__":
    main()
