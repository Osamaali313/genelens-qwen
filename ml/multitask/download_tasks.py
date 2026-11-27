"""Download the GUE tasks used by GeneLens-Multi from the pinned mirror revision; record SHA-256 per file.

Run:  python ml/multitask/download_tasks.py
Output: ml/multitask/data/raw/<gue_name>/{train,dev,test}.csv  +  ml/multitask/data/raw_manifest.json
Raw GUE files are NOT redistributable (licence unstated) and stay local.
"""
from __future__ import annotations

import hashlib
import json
import shutil
from pathlib import Path

from huggingface_hub import hf_hub_download

ROOT = Path(__file__).resolve().parents[2]
REPO = "leannmlindsey/GUE"
REVISION = json.loads((ROOT / "data" / "gue_prom_core_all" / "source_manifest.json").read_text())["revision"]
EMP_MARKS = ["H3", "H3K14ac", "H3K36me3", "H3K4me1", "H3K4me2", "H3K4me3", "H3K79me3", "H3K9ac", "H4", "H4ac"]
GUE_NAMES = (["prom_core_all", "prom_core_tata", "prom_core_notata", "prom_300_all", "prom_300_tata",
              "prom_300_notata"] + [f"human_tf_{i}" for i in range(5)] + [f"mouse_{i}" for i in range(5)]
             + ["splice_reconstructed"]
             + [f"emp_{m}" for m in EMP_MARKS])


def main() -> None:
    out = ROOT / "ml" / "multitask" / "data" / "raw"
    manifest = {"repo": REPO, "revision": REVISION, "files": {}}
    for name in GUE_NAMES:
        (out / name).mkdir(parents=True, exist_ok=True)
        for split in ("train", "dev", "test"):
            src = hf_hub_download(repo_id=REPO, repo_type="dataset", filename=f"GUE/{name}/{split}.csv",
                                  revision=REVISION)
            dst = out / name / f"{split}.csv"
            shutil.copyfile(src, dst)
            manifest["files"][f"{name}/{split}.csv"] = {
                "sha256": hashlib.sha256(dst.read_bytes()).hexdigest(), "bytes": dst.stat().st_size}
    (ROOT / "ml" / "multitask" / "data" / "raw_manifest.json").write_text(json.dumps(manifest, indent=2))
    print(f"downloaded {len(manifest['files'])} files at revision {REVISION}")


if __name__ == "__main__":
    main()
