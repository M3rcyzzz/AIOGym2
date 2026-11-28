"""Example 03: Batched multi-family curriculum VecEnv with truncated BPTT and multi-window stay."""
from __future__ import annotations

import torch

import hflash


def main() -> None:
    torch.manual_seed(7)
    env = hflash.make_vec(
        "full_curriculum",
        num_envs=8,
        seed=202,
        device="cpu",
        grad=True,
        obs_mode="dict",
        reward_mode="huber",
    )
    obs, info = env.reset()
    gain = torch.full((env.ncv, env.nmv), 0.05, requires_grad=True)

    # Roll out 12 steps with a truncated-BPTT graph cut every 6 steps
    total_loss = torch.zeros(())
    for t in range(12):
        if t > 0 and t % 6 == 0:
            env.detach_graph()
        action = torch.tanh((-obs["cv_value"] @ gain) * obs["mv_mask"])
        obs, reward, terminated, truncated, step_info = env.step(action)
        total_loss = total_loss + (-reward.mean())

    total_loss.backward()
    print(f"Window 0 done | total_loss={float(total_loss):.4f} | grad_norm={float(gain.grad.norm()):.4f}")

    # Continue seamlessly onto Window 1 on the exact same plants
    obs_next, win_info = env.resume_next_window()
    with torch.no_grad():
        _, r_next, _, _, _ = env.step(torch.zeros(env.num_envs, env.nmv))
    print(f"Window {win_info['window']} continued | step-0 mean reward={float(r_next.mean()):.4f}")


if __name__ == "__main__":
    main()
