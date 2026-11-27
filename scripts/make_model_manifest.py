"""Write the sidecar manifest that tells the GeneLens app which prompt format a GGUF needs.

    python scripts/make_model_manifest.py models/gguf_v2/genelens-qwen3-4b-promoter-v2-spaced-Q5_K_M.gguf \
        --prompt-version genelens-prompt-v2-spaced

creates models/gguf_v2/genelens-qwen3-4b-promoter-v2-spaced-Q5_K_M.manifest.json (same folder, same stem).  The app
(desktop/src/main/model-manifest.ts) refuses any GGUF whose prompt version it cannot establish, so import the .gguf
and this .manifest.json from the same folder.  The format is documented in docs/PROMPT_FORMATS.md.
"""
from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "ml"))

from genelens.prompts import PROMPT_VERSIONS  # noqa: E402

DEFAULT_BASE_MODEL = "Qwen3-4B-Base (fine-tuned, LoRA merged)"


def sha256_of(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def build_manifest(gguf: Path, prompt_version: str, quant: str | None, base_model: str, sha256: str | None = None) -> dict:
    if prompt_version not in PROMPT_VERSIONS:
        raise ValueError(f"unknown prompt version {prompt_version!r}; known: {PROMPT_VERSIONS}")
    m = re.search(r"(Q\d_[A-Z0-9_]+|F16|BF16)", gguf.name, re.I)
    q = quant or (m.group(1) if m else None)
    if not q:
        raise ValueError("cannot infer the quantisation from the file name; pass --quant")
    return {
        "promptVersion": prompt_version,
        "quant": q.upper(),
        "baseModel": base_model,
        "sha256": sha256 or sha256_of(gguf),
        "createdAt": dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
    }


def manifest_path(gguf: Path) -> Path:
    return gguf.with_name(re.sub(r"\.gguf$", "", gguf.name, flags=re.I) + ".manifest.json")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("gguf", type=Path)
    ap.add_argument("--prompt-version", required=True, choices=PROMPT_VERSIONS)
    ap.add_argument("--quant", help="default: parsed from the file name (Q5_K_M, F16, ...)")
    ap.add_argument("--base-model", default=DEFAULT_BASE_MODEL)
    ap.add_argument("--expect-sha256", help="refuse unless the file hashes to this (e.g. from SHA256SUMS.txt)")
    a = ap.parse_args()
    if not a.gguf.is_file():
        raise SystemExit(f"{a.gguf} not found")
    sha = sha256_of(a.gguf)
    if a.expect_sha256 and a.expect_sha256.lower() != sha:
        raise SystemExit(f"sha256 mismatch: file {sha}, expected {a.expect_sha256.lower()}")
    out = manifest_path(a.gguf)
    out.write_text(json.dumps(build_manifest(a.gguf, a.prompt_version, a.quant, a.base_model, sha), indent=2) + "\n", encoding="utf-8")
    print(f"wrote {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
