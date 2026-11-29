"""Synchronize the standalone `M3rcyzzz/Hflash` repository from `M3rcyzzz/AIOGym2`.

`M3rcyzzz/AIOGym2` is the single source of truth for `hflash/`. This tool exports a clean,
zero-`aio` standalone tree via `scripts/export_hflash.py`, verifies export hygiene and
(optionally) runs an isolated `python -m hflash.bench check` smoke test, then checks or
pushes the exact mirror to `M3rcyzzz/Hflash`.

Usage:
    # Verify whether M3rcyzzz/Hflash main matches current AIOGym2 HEAD byte-for-byte
    python scripts/sync_hflash.py --check

    # Preview diff without pushing
    python scripts/sync_hflash.py --dry-run

    # Incremental idempotent sync push to M3rcyzzz/Hflash main
    python scripts/sync_hflash.py --push

    # Clean orphan reset (wipes prior history & stale branches; used once to replace Hathaway)
    python scripts/sync_hflash.py --push --reset-orphan --prune-other-branches
"""
from __future__ import annotations

import argparse
import os
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Optional, Sequence

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.export_hflash import export_hflash  # noqa: E402

DEFAULT_REMOTE = "https://github.com/M3rcyzzz/Hflash.git"
DEFAULT_BRANCH = "main"
UPSTREAM_SLUG = "M3rcyzzz/AIOGym2"


def _run(
    cmd: Sequence[str],
    *,
    cwd: Optional[Path] = None,
    env: Optional[dict[str, str]] = None,
    check: bool = True,
) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        list(cmd),
        cwd=str(cwd) if cwd is not None else None,
        env=env,
        capture_output=True,
        text=True,
        check=check,
    )


def _git_head_sha(repo: Path) -> str:
    proc = _run(["git", "rev-parse", "HEAD"], cwd=repo, check=False)
    if proc.returncode == 0:
        return proc.stdout.strip()
    return "unknown"


def _git_identity(repo: Path) -> tuple[str, str]:
    name = os.environ.get("HFLASH_GIT_NAME")
    email = os.environ.get("HFLASH_GIT_EMAIL")
    if not name:
        p = _run(["git", "config", "user.name"], cwd=repo, check=False)
        name = p.stdout.strip() if p.returncode == 0 and p.stdout.strip() else "M3rcyzzz"
    if not email:
        p = _run(["git", "config", "user.email"], cwd=repo, check=False)
        email = (
            p.stdout.strip()
            if p.returncode == 0 and p.stdout.strip()
            else "93459361+M3rcyzzz@users.noreply.github.com"
        )
    return name, email


def _verify_exported_runtime(export_dir: Path, *, repo_root: Path = REPO_ROOT) -> None:
    """Run `python -m hflash.bench check` inside an isolated subprocess shielded from AIOGym2."""
    env = dict(os.environ)
    env["PYTHONPATH"] = str(export_dir)
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    env.pop("PYTHONSTARTUP", None)
    probe = (
        "import pathlib, sys\n"
        f"repo = pathlib.Path({str(repo_root.resolve())!r}).resolve()\n"
        f"exp = pathlib.Path({str(export_dir.resolve())!r}).resolve()\n"
        "def _is_repo(p):\n"
        "    try:\n"
        "        return pathlib.Path(p or '.').resolve() == repo\n"
        "    except Exception:\n"
        "        return False\n"
        "sys.path[:] = [p for p in sys.path if not _is_repo(p)]\n"
        "sys.meta_path[:] = [\n"
        "    f for f in sys.meta_path\n"
        "    if 'aiogym2' not in (getattr(f, '__module__', '') or '').lower()\n"
        "    and 'aiogym2' not in repr(f).lower()\n"
        "]\n"
        "for k in [m for m in list(sys.modules) if m in ('aio', 'hflash') or m.startswith(('aio.', 'hflash.'))]:\n"
        "    sys.modules.pop(k, None)\n"
        "try:\n"
        "    import aio\n"
        "    raise AssertionError(f'aio leaked into standalone Hflash env: {aio.__file__}')\n"
        "except ModuleNotFoundError:\n"
        "    pass\n"
        "import hflash\n"
        "hf_path = pathlib.Path(hflash.__file__).resolve()\n"
        "assert exp in hf_path.parents, f'hflash imported from wrong location: {hf_path}'\n"
        "gates = hflash.conform(steps=12)\n"
        "bad = [(g.name, g.detail) for g in gates if not g.passed]\n"
        "assert len(gates) == 7 and not bad, f'conform failed: {bad}'\n"
        "print('HFLASH_SYNC_CONFORM_OK', len(gates))\n"
    )
    proc = _run([sys.executable, "-c", probe], cwd=export_dir, env=env, check=False)
    if proc.returncode != 0:
        raise RuntimeError(
            f"Isolated standalone Hflash verification failed (exit {proc.returncode}):\n"
            f"STDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
        )


def _mirror_tree(src_dir: Path, dst_git_dir: Path) -> None:
    """Replace all files/dirs in `dst_git_dir` (except `.git`) with an exact copy of `src_dir`."""
    for child in list(dst_git_dir.iterdir()):
        if child.name == ".git":
            continue
        if child.is_dir() and not child.is_symlink():
            shutil.rmtree(child)
        else:
            child.unlink()

    for child in sorted(src_dir.iterdir()):
        if child.name == ".git":
            continue
        target = dst_git_dir / child.name
        if child.is_dir():
            shutil.copytree(child, target)
        else:
            shutil.copy2(child, target)


def _diff_trees(expected_dir: Path, actual_dir: Path) -> tuple[list[str], list[str], list[str]]:
    """Return `(added, removed, modified)` relative paths comparing `expected_dir` against `actual_dir`."""
    def _scan(root: Path) -> dict[str, Path]:
        out: dict[str, Path] = {}
        for p in sorted(root.rglob("*")):
            rel = p.relative_to(root)
            if ".git" in rel.parts or "__pycache__" in rel.parts or p.name == ".DS_Store":
                continue
            if p.suffix in (".pyc", ".pyo"):
                continue
            if p.is_file():
                out[rel.as_posix()] = p
        return out

    exp = _scan(expected_dir)
    act = _scan(actual_dir)
    added = sorted(set(exp) - set(act))
    removed = sorted(set(act) - set(exp))
    modified = sorted(k for k in (set(exp) & set(act)) if exp[k].read_bytes() != act[k].read_bytes())
    return added, removed, modified


def _clone_remote(remote: str, branch: str, dest: Path) -> bool:
    """Clone `remote` into `dest`. Returns True if `branch` existed remotely, False if empty repo."""
    proc = _run(["git", "clone", "--branch", branch, "--single-branch", remote, str(dest)], check=False)
    if proc.returncode == 0:
        return True
    # Fallback for empty repo or non-existent branch
    if dest.exists():
        shutil.rmtree(dest)
    proc2 = _run(["git", "clone", remote, str(dest)], check=False)
    if proc2.returncode != 0:
        raise RuntimeError(f"git clone failed for {remote}:\n{proc2.stderr}")
    has_head = _run(["git", "rev-parse", "--verify", "HEAD"], cwd=dest, check=False).returncode == 0
    if has_head:
        _run(["git", "checkout", "-B", branch], cwd=dest)
    else:
        _run(["git", "checkout", "--orphan", branch], cwd=dest)
    return has_head


def _extract_synced_from(commit_msg: str) -> Optional[str]:
    m = re.search(r"^Synced-From:\s*(\S+)\s*$", commit_msg, re.MULTILINE)
    return m.group(1) if m else None


def sync_hflash(
    *,
    remote: str = DEFAULT_REMOTE,
    branch: str = DEFAULT_BRANCH,
    repo_root: Path = REPO_ROOT,
    mode: str = "check",
    reset_orphan: bool = False,
    prune_other_branches: bool = False,
    skip_verify: bool = False,
    commit_message: Optional[str] = None,
) -> dict[str, object]:
    """Run check / dry-run / status / push sync between `AIOGym2` and standalone `Hflash`."""
    if mode not in ("check", "dry-run", "push", "status"):
        raise ValueError(f"Unsupported mode: {mode!r}")

    src_sha = _git_head_sha(repo_root)
    short_sha = src_sha[:7]
    author_name, author_email = _git_identity(repo_root)

    with tempfile.TemporaryDirectory(prefix="hflash-sync-") as td:
        td_path = Path(td)
        export_dir = td_path / "export"
        clone_dir = td_path / "remote"

        export_hflash(export_dir, repo_root=repo_root, overwrite=True)
        if not skip_verify and mode in ("dry-run", "push"):
            # Verify on an isolated copy so runtime imports/caches can never mutate `export_dir`.
            verify_dir = td_path / "verify"
            shutil.copytree(export_dir, verify_dir)
            _verify_exported_runtime(verify_dir, repo_root=repo_root)

        has_remote_head = _clone_remote(remote, branch, clone_dir)
        remote_head_before = _git_head_sha(clone_dir) if has_remote_head else None
        remote_msg = (
            _run(["git", "log", "-1", "--pretty=%B"], cwd=clone_dir, check=False).stdout.strip()
            if has_remote_head
            else ""
        )
        synced_from = _extract_synced_from(remote_msg)

        added, removed, modified = _diff_trees(export_dir, clone_dir)
        in_sync = (not added and not removed and not modified) and has_remote_head

        result: dict[str, object] = {
            "mode": mode,
            "source_sha": src_sha,
            "remote": remote,
            "branch": branch,
            "remote_head_before": remote_head_before,
            "remote_synced_from": synced_from,
            "in_sync": in_sync,
            "added": added,
            "removed": removed,
            "modified": modified,
            "pushed": False,
            "pruned_branches": [],
            "remote_head_after": remote_head_before,
        }

        if mode in ("check", "dry-run", "status"):
            return result

        # mode == "push"
        _run(["git", "config", "user.name", author_name], cwd=clone_dir)
        _run(["git", "config", "user.email", author_email], cwd=clone_dir)

        if in_sync and not reset_orphan:
            if prune_other_branches:
                result["pruned_branches"] = _prune_remote_branches(clone_dir, keep=branch)
            return result

        if reset_orphan:
            orphan_tmp = f"__orphan_{branch}"
            _run(["git", "checkout", "--orphan", orphan_tmp], cwd=clone_dir)
            _run(["git", "rm", "-rf", "--ignore-unmatch", "."], cwd=clone_dir)
            _mirror_tree(export_dir, clone_dir)
            _run(["git", "add", "-A"], cwd=clone_dir)
            msg = commit_message or (
                "Initial release of Hflash (standalone differentiable process control Gym & AIOGym-Bench H5)\n\n"
                f"Synced-From: {UPSTREAM_SLUG}@{src_sha}"
            )
            _run(["git", "commit", "-m", msg], cwd=clone_dir)
            _run(["git", "branch", "-M", orphan_tmp, branch], cwd=clone_dir)
            _run(["git", "push", "--force", "origin", branch], cwd=clone_dir)
        else:
            _mirror_tree(export_dir, clone_dir)
            _run(["git", "add", "-A"], cwd=clone_dir)
            st = _run(["git", "status", "--porcelain"], cwd=clone_dir).stdout.strip()
            if not st:
                return result
            msg = commit_message or (
                f"sync(hflash): mirror {UPSTREAM_SLUG}@{short_sha}\n\n"
                f"Synced-From: {UPSTREAM_SLUG}@{src_sha}"
            )
            _run(["git", "commit", "-m", msg], cwd=clone_dir)
            _run(["git", "push", "origin", branch], cwd=clone_dir)

        result["pushed"] = True
        result["remote_head_after"] = _git_head_sha(clone_dir)
        result["in_sync"] = True
        if prune_other_branches:
            result["pruned_branches"] = _prune_remote_branches(clone_dir, keep=branch)
        return result


def _prune_remote_branches(clone_dir: Path, *, keep: str) -> list[str]:
    """Delete all remote branches other than `keep` (used to clean stale Hathaway branches)."""
    proc = _run(["git", "ls-remote", "--heads", "origin"], cwd=clone_dir, check=True)
    pruned: list[str] = []
    for line in proc.stdout.splitlines():
        parts = line.split()
        if len(parts) != 2 or not parts[1].startswith("refs/heads/"):
            continue
        bname = parts[1][len("refs/heads/") :]
        if bname == keep:
            continue
        _run(["git", "push", "origin", "--delete", bname], cwd=clone_dir, check=True)
        pruned.append(bname)
    return pruned


def main(argv: Optional[list[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="Sync standalone M3rcyzzz/Hflash from M3rcyzzz/AIOGym2.")
    grp = ap.add_mutually_exclusive_group(required=True)
    grp.add_argument("--check", action="store_true", help="Exit 0 if remote Hflash matches export byte-for-byte, else 1.")
    grp.add_argument("--dry-run", action="store_true", help="Export, verify conform(), and print diff without pushing.")
    grp.add_argument("--status", action="store_true", help="Show Synced-From metadata and drift summary.")
    grp.add_argument("--push", action="store_true", help="Export, verify conform(), and push mirror commit to remote.")
    ap.add_argument("--remote", default=DEFAULT_REMOTE, help=f"Target git remote URL (default: {DEFAULT_REMOTE}).")
    ap.add_argument("--branch", default=DEFAULT_BRANCH, help=f"Target branch name (default: {DEFAULT_BRANCH}).")
    ap.add_argument(
        "--reset-orphan",
        action="store_true",
        help="With --push: create a fresh orphan commit and force-push to wipe prior history.",
    )
    ap.add_argument(
        "--prune-other-branches",
        action="store_true",
        help="With --push: delete all remote branches other than --branch.",
    )
    ap.add_argument("--skip-verify", action="store_true", help="Skip isolated hflash.conform() runtime check.")
    ap.add_argument("--message", default=None, help="Override sync commit message.")
    args = ap.parse_args(argv)

    mode = "check" if args.check else "dry-run" if args.dry_run else "status" if args.status else "push"
    res = sync_hflash(
        remote=args.remote,
        branch=args.branch,
        mode=mode,
        reset_orphan=args.reset_orphan,
        prune_other_branches=args.prune_other_branches,
        skip_verify=args.skip_verify,
        commit_message=args.message,
    )

    added = res["added"]
    removed = res["removed"]
    modified = res["modified"]
    print(f"Source: {UPSTREAM_SLUG}@{str(res['source_sha'])[:12]}")
    print(f"Remote: {res['remote']} ({res['branch']}) head={res['remote_head_before']} synced_from={res['remote_synced_from']}")
    print(f"Diff:   +{len(added)} added, -{len(removed)} removed, ~{len(modified)} modified")
    for label, items in (("+", added), ("-", removed), ("~", modified)):
        for p in items[:25]:
            print(f"  {label} {p}")
        if len(items) > 25:
            print(f"  ... ({len(items) - 25} more)")

    if mode == "push":
        if res["pushed"]:
            print(f"Pushed cleanly -> {res['remote_head_after']}")
        else:
            print("Already in sync — nothing to push.")
        if res["pruned_branches"]:
            print(f"Pruned remote branches: {', '.join(res['pruned_branches'])}")
        return 0
    if mode == "check":
        if res["in_sync"]:
            print("IN SYNC: remote Hflash matches current AIOGym2 export byte-for-byte.")
            return 0
        print("OUT OF SYNC: run `python scripts/sync_hflash.py --push` to synchronize.")
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
