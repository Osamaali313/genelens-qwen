"""Generate ml/multitask/prompt_fixture.json: [{task, sequence, prompt}] for byte-for-byte TS parity tests.

Uses synthetic, deterministic sequences (no GUE data is redistributed): per task a correct-length sequence, a
sequence with an N, a reversed-length edge (short) and a long one.  The TS implementation must reproduce `prompt`
exactly (UTF-8, '\n' newlines, no trailing newline).
"""
from __future__ import annotations

import json
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from prompts_multi import build_prompt, load_registry  # noqa: E402


def main() -> None:
    rnd = random.Random(3407)
    rows = []
    for t in load_registry()["tasks"]:
        L = t["expected_length_bp"]
        seqs = ["".join(rnd.choice("ACGT") for _ in range(L)),
                "".join(rnd.choice("ACGT") for _ in range(L))[: L // 2] + "N" + "".join(rnd.choice("ACGT") for _ in range(L - L // 2 - 1)),
                "ACGT", "A" * (L + 25)]
        rows += [{"task": t["id"], "sequence": s, "prompt": build_prompt(t["id"], s)} for s in seqs]
    (Path(__file__).resolve().parent / "prompt_fixture.json").write_text(json.dumps(rows, indent=1), encoding="utf-8")
    print(len(rows), "fixture rows")


if __name__ == "__main__":
    main()
