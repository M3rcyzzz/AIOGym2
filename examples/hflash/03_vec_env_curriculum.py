"""Example 03: Batched multi-family curriculum VecEnv with zero-copy PyTorch tensors and multi-window stay."""
from __future__ import annotations

import torch

import hflash


def main() -> None:
    torch.manual_seed(7)
    env = hflash.make_vec(
        "nodiff_curriculum",
        num_envs=8,
        seed=202,
        device="cpu",
        tensors=True,
        obs_mode="dict",
        reward_mode="huber",
    )
    obs, info = env.reset()
    gain = torch.full((env.ncv, env.nmv), 0.05)

    # Fast torch.no_grad() rollout across 12 steps (zero simulator autograd overhead)
    total_loss = 0.0
    with torch.no_grad():
        for _ in range(12):
            action = torch.tanh((-obs["cv_value"] @ gain) * obs["mv_mask"])
            obs, reward, terminated, truncated, step_info = env.step(action)
            total_loss += float((-reward.mean()).item())

    ps = env.physics_state()
    print(f"Window 0 done | total_loss={total_loss:.4f} | delay_buffer={tuple(ps.delay_buffer.shape)}")

    # Continue seamlessly onto Window 1 on the exact same plants
    obs_next, win_info = env.resume_next_window()
    with torch.no_grad():
        _, r_next, _, _, _ = env.step(torch.zeros(env.num_envs, env.nmv))
    print(f"Window {win_info['window']} continued | step-0 mean reward={float(r_next.mean()):.4f}")


if __name__ == "__main__":
    main()
