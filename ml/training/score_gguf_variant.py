"""Run ml/evaluation/score_gguf.py with the spaced one-token-per-base prompt (v2-spaced parity check).

    python ml/training/score_gguf_variant.py --gguf X.gguf --split dev --name gguf_v2_Q5_K_M_dev --out DIR \
        --server /content/llama.cpp/build/bin/llama-server --n 1000 --compare run_v2/dev_predictions_tuned.csv

score_gguf.py itself is unchanged: its module-level build_prompt is replaced by build_prompt(format_sequence(seq, "spaced")),
so the llama-server request carries exactly the prompt the HF model was trained and scored with.  DEV ONLY: the
frozen test split is refused here (HF scoring of the test split is done once by score_split_variant.py).
"""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
for p in (ROOT / "ml", ROOT / "ml" / "evaluation", Path(__file__).resolve().parent):
    sys.path.insert(0, str(p))

import score_gguf  # noqa: E402
from genelens.prompts import build_prompt  # noqa: E402
from seqformat import format_sequence  # noqa: E402

FMT = "spaced"

if __name__ == "__main__":
    if "--split" in sys.argv and sys.argv[sys.argv.index("--split") + 1] == "test":
        raise SystemExit("score_gguf_variant.py is dev-only; the frozen test split is not scored through GGUF here")
    score_gguf.build_prompt = lambda s: build_prompt(format_sequence(s, FMT))
    score_gguf.main()
