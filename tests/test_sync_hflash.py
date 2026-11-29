"""Automated tests for `scripts/sync_hflash.py` (orphan reset, branch pruning, idempotent sync, drift detection)."""
from __future__ import annotations

import pathlib
import subprocess
import sys

REPO_ROOT = pathlib.Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.sync_hflash import sync_hflash  # noqa: E402


def _git(cmd: list[str], cwd: pathlib.Path) -> str:
    proc = subprocess.run(["git", *cmd], cwd=str(cwd), capture_output=True, text=True, check=True)
    return proc.stdout.strip()


def _init_legacy_hathaway_bare(tmp_path: pathlib.Path) -> pathlib.Path:
    """Create a local bare repo mimicking the legacy `M3rcyzzz/Hathaway` repo with old history & stale branches."""
    bare = tmp_path / "Hflash.git"
    seed = tmp_path / "seed_hathaway"
    _git(["init", "--bare", str(bare)], cwd=tmp_path)
    _git(["clone", str(bare), str(seed)], cwd=tmp_path)
    _git(["config", "user.name", "Test"], cwd=seed)
    _git(["config", "user.email", "test@example.com"], cwd=seed)
    _git(["checkout", "-b", "main"], cwd=seed)
    (seed / "hathaway").mkdir()
    (seed / "hathaway" / "__init__.py").write_text("# legacy hathaway\n", encoding="utf-8")
    (seed / "README.md").write_text("# Old Hathaway\n", encoding="utf-8")
    _git(["add", "-A"], cwd=seed)
    _git(["commit", "-m", "old hathaway commit 1"], cwd=seed)
    (seed / "hathaway" / "old.txt").write_text("stale\n", encoding="utf-8")
    _git(["add", "-A"], cwd=seed)
    _git(["commit", "-m", "old hathaway commit 2"], cwd=seed)
    _git(["push", "-u", "origin", "main"], cwd=seed)
    # Add two stale branches mimicking claude/naming-1114 and claude/naming-mpc
    _git(["checkout", "-b", "claude/naming-1114"], cwd=seed)
    _git(["push", "-u", "origin", "claude/naming-1114"], cwd=seed)
    _git(["checkout", "-b", "claude/naming-mpc"], cwd=seed)
    _git(["push", "-u", "origin", "claude/naming-mpc"], cwd=seed)
    return bare


def test_sync_hflash_orphan_reset_prune_idempotent_and_drift(tmp_path: pathlib.Path):
    bare = _init_legacy_hathaway_bare(tmp_path)

    # 1. Before sync: --check reports out of sync
    before = sync_hflash(remote=str(bare), mode="check", skip_verify=True)
    assert before["in_sync"] is False
    assert "hathaway/__init__.py" in before["removed"]
    assert "hflash/__init__.py" in before["added"]

    # 2. Clean orphan reset + prune stale branches (with real isolated conform check enabled!)
    res = sync_hflash(
        remote=str(bare),
        mode="push",
        reset_orphan=True,
        prune_other_branches=True,
        skip_verify=False,
    )
    assert res["pushed"] is True
    assert res["in_sync"] is True
    assert set(res["pruned_branches"]) == {"claude/naming-1114", "claude/naming-mpc"}

    # Verify bare repo has ONLY main, exactly 1 commit, zero legacy hathaway files, and Synced-From trailer
    inspect_dir = tmp_path / "inspect"
    _git(["clone", "--branch", "main", str(bare), str(inspect_dir)], cwd=tmp_path)
    heads = _git(["ls-remote", "--heads", "origin"], cwd=inspect_dir).splitlines()
    assert len(heads) == 1 and heads[0].endswith("refs/heads/main")
    assert _git(["rev-list", "--count", "HEAD"], cwd=inspect_dir) == "1"
    assert not (inspect_dir / "hathaway").exists()
    assert (inspect_dir / "hflash" / "__init__.py").exists()
    assert (inspect_dir / "pyproject.toml").exists()
    assert (inspect_dir / ".github" / "workflows" / "ci.yml").exists()
    msg = _git(["log", "-1", "--pretty=%B"], cwd=inspect_dir)
    assert "Synced-From: M3rcyzzz/AIOGym2@" in msg

    # 3. --check now returns in_sync=True
    chk = sync_hflash(remote=str(bare), mode="check", skip_verify=True)
    assert chk["in_sync"] is True
    assert chk["added"] == [] and chk["removed"] == [] and chk["modified"] == []

    # 4. Re-running incremental --push is a strict no-op (same commit SHA)
    head_after_reset = res["remote_head_after"]
    noop = sync_hflash(remote=str(bare), mode="push", skip_verify=True)
    assert noop["pushed"] is False
    assert noop["remote_head_after"] == head_after_reset

    # 5. Simulate drift in remote Hflash -> --check catches it, incremental --push restores exact sync
    _git(["config", "user.name", "Test"], cwd=inspect_dir)
    _git(["config", "user.email", "test@example.com"], cwd=inspect_dir)
    (inspect_dir / "README.md").write_text("# Drifted\n", encoding="utf-8")
    _git(["add", "README.md"], cwd=inspect_dir)
    _git(["commit", "-m", "simulate drift"], cwd=inspect_dir)
    _git(["push", "origin", "main"], cwd=inspect_dir)

    drifted = sync_hflash(remote=str(bare), mode="check", skip_verify=True)
    assert drifted["in_sync"] is False
    assert drifted["modified"] == ["README.md"]

    fixed = sync_hflash(remote=str(bare), mode="push", skip_verify=True)
    assert fixed["pushed"] is True
    assert fixed["remote_head_after"] != head_after_reset
    assert sync_hflash(remote=str(bare), mode="check", skip_verify=True)["in_sync"] is True
