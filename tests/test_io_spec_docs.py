"""Consistency and hygiene checks for the engineering I/O specification docs and READMEs."""
from __future__ import annotations

import json
from pathlib import Path
import re

REPO_ROOT = Path(__file__).resolve().parents[1]
LINK_RE = re.compile(r"\[[^\]]+\]\(([^)]+)\)")
PR_NUM_RE = re.compile(r"(?:^|[\s(])#\d{3,}\b")
SHA_RE = re.compile(r"\b(?=[0-9a-f]{7,40}\b)(?=.*[0-9])(?=.*[a-f])[0-9a-f]+\b")
JSON_BLOCK_RE = re.compile(r"```json\s*\n(.*?)\n```", re.DOTALL)

# Internal neural-network / simulator-plumbing tokens that MUST NEVER leak into the
# engineering-facing I/O specification or README I/O sections.
FORBIDDEN_INTERNAL_NETWORK_TERMS: tuple[str, ...] = (
    "ObsV2",
    "ObsV2State",
    "CV_V2_FIELDS",
    "MV_V2_FIELDS",
    "F_CV_V2",
    "F_MV_V2",
    "F_PRIOR_V2",
    "hist_ring",
    "symlog",
    "M5State",
    "M5Policy",
    "M5Config",
    "OBS_KEYS_V3",
    "WIRED_PUBLIC_OBS_REQUIRED_KEYS",
    "export_deploy_actor_checkpoint",
    "FORBIDDEN_DEPLOY_KEY_SUBSTRINGS",
    "PublicSpec",
    "WiringRole",
    "outer_pi_sp",
    "built_in_sp",
    "direct_actuator",
    "weights_only",
    "actor.pt",
    "state_dict",
    "(B, C, M, 3)",
    "(C, M, 3)",
)


def _readme_io_sections() -> dict[str, str]:
    en = (REPO_ROOT / "README.md").read_text(encoding="utf-8")
    en_sec = en.split("## Input / Output Specification", 1)[1].split("## Working from source", 1)[0]
    zh = (REPO_ROOT / "README.zh-CN.md").read_text(encoding="utf-8")
    zh_sec = zh.split("## 输入输出结构规范", 1)[1].split("## 本地运行", 1)[0]
    return {"README.md#io": en_sec, "README.zh-CN.md#io": zh_sec}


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


def test_io_spec_en_zh_structural_parity() -> None:
    en = (REPO_ROOT / "docs/io-spec.md").read_text(encoding="utf-8")
    zh = (REPO_ROOT / "docs/io-spec.zh-CN.md").read_text(encoding="utf-8")

    assert "(io-spec.zh-CN.md)" in en
    assert "(io-spec.md)" in zh

    en_h2 = [line for line in en.splitlines() if line.startswith("## ")]
    zh_h2 = [line for line in zh.splitlines() if line.startswith("## ")]
    assert len(en_h2) == len(zh_h2) == 4

    en_h3 = [line for line in en.splitlines() if line.startswith("### ")]
    zh_h3 = [line for line in zh.splitlines() if line.startswith("### ")]
    assert len(en_h3) == len(zh_h3) == 13


def test_io_spec_covers_core_engineering_contract() -> None:
    schema = json.loads((REPO_ROOT / "docs/aio-control-v1.schema.json").read_text(encoding="utf-8"))
    required_top_keys = set(schema["required"])

    core_tokens = (
        "requested",
        "accepted",
        "actual",
        "may_couple",
        "direction",
        "direction_known",
        "in-flight unconfirmed",
        "aio.control/v1",
        "aio-control-v1.schema.json",
        "SIS",
    )
    handover_numbers = ("54.28", "60.0", "46.0", "49.44", "5.0", "4.69", "50.7")

    for rel in ("docs/io-spec.md", "docs/io-spec.zh-CN.md"):
        text = (REPO_ROOT / rel).read_text(encoding="utf-8")
        for tok in core_tokens:
            assert tok in text, f"{rel} missing core engineering concept {tok!r}"
        for num in handover_numbers:
            assert num in text, f"{rel} missing numerical handover value {num!r}"

        # Validate embedded JSON blocks parse cleanly and first block matches aio.control/v1 required keys.
        blocks = JSON_BLOCK_RE.findall(text)
        assert len(blocks) >= 2, f"{rel} should include point-table and response JSON examples"
        point_table = json.loads(blocks[0])
        assert point_table["version"] == "aio.control/v1"
        assert required_top_keys.issubset(point_table.keys())
        response_example = json.loads(blocks[1])
        assert response_example["version"] == "aio.control/v1"
        assert "moves" in response_example and isinstance(response_example["moves"], dict)

    for label, sec in _readme_io_sections().items():
        for tok in ("requested", "accepted", "actual", "may_couple", "direction", "direction_known", "SIS", "aio-control-v1.schema.json"):
            assert tok in sec, f"{label} missing core engineering concept {tok!r}"


def test_io_spec_free_of_internal_network_jargon() -> None:
    targets: dict[str, str] = {
        "docs/io-spec.md": (REPO_ROOT / "docs/io-spec.md").read_text(encoding="utf-8"),
        "docs/io-spec.zh-CN.md": (REPO_ROOT / "docs/io-spec.zh-CN.md").read_text(encoding="utf-8"),
        **_readme_io_sections(),
    }
    for label, text in targets.items():
        for forbidden in FORBIDDEN_INTERNAL_NETWORK_TERMS:
            assert forbidden not in text, f"Internal neural/simulator term {forbidden!r} leaked into {label}"


def test_io_spec_docs_free_of_internal_pr_numbers_and_shas() -> None:
    targets: dict[str, str] = {
        "docs/io-spec.md": (REPO_ROOT / "docs/io-spec.md").read_text(encoding="utf-8"),
        "docs/io-spec.zh-CN.md": (REPO_ROOT / "docs/io-spec.zh-CN.md").read_text(encoding="utf-8"),
        **_readme_io_sections(),
    }
    for label, text in targets.items():
        assert PR_NUM_RE.search(text) is None, f"Internal PR/issue number leaked into {label}"
        assert SHA_RE.search(text) is None, f"Commit SHA leaked into {label}"
