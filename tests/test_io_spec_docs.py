"""Consistency checks linking README / docs/io-spec*.md to live I/O contracts."""
from __future__ import annotations

from pathlib import Path
import re

from aio.m4.m5_controller import WIRED_PUBLIC_OBS_REQUIRED_KEYS
from aio.m4.obs_v2 import CV_V2_FIELDS, F_CV_V2, F_MV_V2, F_PRIOR_V2, MV_V2_FIELDS, OBS_CONTRACT_V2_VERSION
from aio.m5_search.policy_init import FORBIDDEN_DEPLOY_KEY_SUBSTRINGS
from hflash.protocol.obs import OBS_KEYS_V3
from hflash.wiring import IN_FLIGHT_POLICY_NAMES, ROLE_NAMES, ZERO_DELTA_NAMES

REPO_ROOT = Path(__file__).resolve().parents[1]
LINK_RE = re.compile(r"\[[^\]]+\]\(([^)]+)\)")
PR_NUM_RE = re.compile(r"(?:^|[\s(])#\d{3,}\b")
SHA_RE = re.compile(r"\b(?=[0-9a-f]{7,40}\b)(?=.*[0-9])(?=.*[a-f])[0-9a-f]+\b")


def _check_relative_links(doc_path: Path) -> None:
    text = doc_path.read_text(encoding="utf-8")
    for raw_target in LINK_RE.findall(text):
        target = raw_target.strip()
        if not target or target.startswith(("http://", "https://", "mailto:", "#")):
            continue
        rel_part = target.split("#", 1)[0]
        resolved = (doc_path.parent / rel_part).resolve()
        assert resolved.exists(), f"Broken relative link {raw_target!r} in {doc_path.relative_to(REPO_ROOT)}"


def test_readme_and_io_spec_relative_links_resolve() -> None:
    for rel in ("README.md", "README.zh-CN.md", "docs/io-spec.md", "docs/io-spec.zh-CN.md"):
        _check_relative_links(REPO_ROOT / rel)


def test_readmes_include_io_spec_section_and_links() -> None:
    en = (REPO_ROOT / "README.md").read_text(encoding="utf-8")
    zh = (REPO_ROOT / "README.zh-CN.md").read_text(encoding="utf-8")

    assert "## Input / Output Specification" in en
    assert "## 输入输出结构规范" in zh

    for doc in (en, zh):
        assert "docs/io-spec.md" in doc
        assert "docs/io-spec.zh-CN.md" in doc
        assert "docs/aio-control-v1.md" in doc
        assert "docs/aio-control-v1.schema.json" in doc


def test_io_spec_docs_match_live_code_fields() -> None:
    assert F_CV_V2 == 25
    assert F_MV_V2 == 16
    assert F_PRIOR_V2 == 3

    for rel in ("docs/io-spec.md", "docs/io-spec.zh-CN.md"):
        text = (REPO_ROOT / rel).read_text(encoding="utf-8")
        assert OBS_CONTRACT_V2_VERSION in text, f"{rel} missing {OBS_CONTRACT_V2_VERSION}"

        for field in CV_V2_FIELDS:
            assert f"`{field}`" in text, f"{rel} missing ObsV2 CV field `{field}`"
        for field in MV_V2_FIELDS:
            assert f"`{field}`" in text, f"{rel} missing ObsV2 MV field `{field}`"
        for key in OBS_KEYS_V3:
            assert f"`{key}`" in text, f"{rel} missing Obs v3 key `{key}`"
        for key in WIRED_PUBLIC_OBS_REQUIRED_KEYS:
            assert f"`{key}`" in text, f"{rel} missing wired public key `{key}`"
        for role in ROLE_NAMES:
            assert f"`{role}`" in text, f"{rel} missing WiringRole `{role}`"
        for policy in IN_FLIGHT_POLICY_NAMES:
            assert policy in text, f"{rel} missing InFlightPolicy `{policy}`"
        for zd in ZERO_DELTA_NAMES:
            assert zd in text, f"{rel} missing ZeroDeltaPolicy `{zd}`"
        for frag in FORBIDDEN_DEPLOY_KEY_SUBSTRINGS:
            assert f"`{frag}`" in text, f"{rel} missing forbidden deploy key `{frag}`"


def test_io_spec_docs_free_of_internal_pr_numbers_and_shas() -> None:
    for rel in ("docs/io-spec.md", "docs/io-spec.zh-CN.md"):
        text = (REPO_ROOT / rel).read_text(encoding="utf-8")
        assert PR_NUM_RE.search(text) is None, f"Internal PR/issue number leaked into {rel}"
        assert SHA_RE.search(text) is None, f"Commit SHA leaked into {rel}"

    # Also verify the newly added README I/O sections remain free of internal PR numbers & SHAs.
    en = (REPO_ROOT / "README.md").read_text(encoding="utf-8")
    en_sec = en.split("## Input / Output Specification", 1)[1].split("## Working from source", 1)[0]
    assert PR_NUM_RE.search(en_sec) is None
    assert SHA_RE.search(en_sec) is None

    zh = (REPO_ROOT / "README.zh-CN.md").read_text(encoding="utf-8")
    zh_sec = zh.split("## 输入输出结构规范", 1)[1].split("## 本地运行", 1)[0]
    assert PR_NUM_RE.search(zh_sec) is None
    assert SHA_RE.search(zh_sec) is None
