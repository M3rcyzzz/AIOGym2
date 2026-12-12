"""Build the ModelScope copy of the AIO1 release from the Hugging Face staging folder.

ModelScope shows README.md, so the Chinese card (README_zh.md) becomes README.md with ModelScope
front matter, and the English HF card becomes README_en.md. Everything else (model.safetensors, config.json,
code/, modeling_aio.py, LICENSE and eval/ if any) is copied unchanged, so the two hubs carry the same files.

  python release/modelscope/build.py --hf HF_STAGING_DIR --out MS_STAGING_DIR --ms-repo OWNER/AIO1
then upload with: modelscope upload OWNER/AIO1 MS_STAGING_DIR --repo-type model
(that upload deletes nothing: what is no longer in the folder goes with HubApi().delete_files).
"""
import argparse, re, shutil
from pathlib import Path

FRONT = """---
frameworks:
- Pytorch
license: MIT
language:
- zh
- en
tags:
- process-control
- advanced-process-control
- safetensors
---

"""


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--hf', type=Path, required=True, help='HF staging dir (README.md, README_zh.md, weights ...)')
    ap.add_argument('--out', type=Path, required=True)
    ap.add_argument('--ms-repo', required=True, help='ModelScope repo id, e.g. OWNER/AIO1')
    a = ap.parse_args()
    hf, out = a.hf.resolve(), a.out.resolve()
    if hf.is_relative_to(out) or out.is_relative_to(hf) or Path.cwd().is_relative_to(out):
        ap.error("Choose a separate output directory outside the source")
    for name in ("README.md", "README_zh.md", "config.json", "model.safetensors", "modeling_aio.py"):
        if not (hf / name).is_file():
            ap.error(f"Missing input file: {name}")
    if a.out.exists():
        shutil.rmtree(a.out)
    shutil.copytree(a.hf, a.out, ignore=shutil.ignore_patterns('.cache', '.git*', '__pycache__'))
    en = (a.hf/'README.md').read_text(encoding='utf-8')
    en = re.sub(r'\A---\n.*?\n---\n+', '', en, flags=re.S)           # HF front matter
    en = en.replace('[中文](README_zh.md)', '[中文](README.md)')
    en = en.replace('[README_zh.md](README_zh.md)', '[README.md](README.md)')
    en = en.replace('huggingface_hub', 'modelscope')
    en = en.replace('snapshot_download("M3rcyzzz/AIO1")', f'snapshot_download("{a.ms_repo}")')
    en = en.replace(
        '[ModelScope](https://www.modelscope.cn/models/M3rcyzzz/AIO1)',
        '[Hugging Face](https://huggingface.co/M3rcyzzz/AIO1)',
    )
    zh = (a.hf/'README_zh.md').read_text(encoding='utf-8')
    zh = zh.replace('[English](README.md)', '[English](README_en.md)')
    zh = zh.replace('huggingface_hub', 'modelscope')
    zh = zh.replace('snapshot_download("M3rcyzzz/AIO1")', f'snapshot_download("{a.ms_repo}")')
    zh = zh.replace(
        '[ModelScope](https://www.modelscope.cn/models/M3rcyzzz/AIO1)',
        '[Hugging Face](https://huggingface.co/M3rcyzzz/AIO1)',
    )
    note = (f'> 本仓库与 Hugging Face [M3rcyzzz/AIO1](https://huggingface.co/M3rcyzzz/AIO1) 同步，模型权重、配置和推理代码相同。'
            f'下文示例使用 ModelScope 下载。\n\n')
    zh = zh.replace('\n\nAIO1 是', '\n\n'+note+'AIO1 是', 1)
    en = en.replace('\n\n**AIO1** is', f'\n\n> Mirror of Hugging Face [M3rcyzzz/AIO1](https://huggingface.co/M3rcyzzz/AIO1) on ModelScope ({a.ms_repo}). The model weights, configuration and inference code match.\n\n**AIO1** is', 1)
    if 'Mirror of Hugging Face' not in en:
        en = en.replace('\n\nAIO1 is', f'\n\n> Mirror of Hugging Face [M3rcyzzz/AIO1](https://huggingface.co/M3rcyzzz/AIO1) on ModelScope ({a.ms_repo}). The model weights, configuration and inference code match.\n\nAIO1 is', 1)
    (a.out/'README.md').write_text(FRONT+zh, encoding='utf-8')
    (a.out/'README_en.md').write_text(en, encoding='utf-8')
    (a.out/'README_zh.md').unlink()
    print(sorted(str(p.relative_to(a.out)) for p in a.out.rglob('*') if p.is_file())[:8], '...')


if __name__ == '__main__':
    main()
