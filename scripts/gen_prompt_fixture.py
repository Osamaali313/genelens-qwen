"""Generate desktop/tests/fixtures/prompt_formats_parity.json: the byte-for-byte parity fixture for BOTH prompt versions.

    python scripts/gen_prompt_fixture.py          # (re)write the fixture
    python scripts/gen_prompt_fixture.py --check  # exit 1 if the committed fixture differs from what Python produces

Every `prompts[<version>]` is produced by the ml/genelens/prompts.py builder and cross-checked against the exact
transformation the training/scoring scripts use (ml/training/seqformat.format_sequence followed by the unchanged raw
prompt), so this file is the single ground truth that desktop/src/shared/prompt.ts and desktop/scripts/lib/prompt.mjs
must reproduce.  Sequences are synthetic and seeded (no GUE data is redistributed).  Written with ensure_ascii=True so
non-BMP characters and lone surrogates survive the round trip through any JSON reader.
"""
from __future__ import annotations

import json
import random
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "ml"))
sys.path.insert(0, str(ROOT / "ml" / "training"))

from genelens.prompts import PROMPT_VERSION_RAW, PROMPT_VERSION_SPACED, build_prompt  # noqa: E402
from seqformat import format_sequence  # noqa: E402

OUT = ROOT / "desktop" / "tests" / "fixtures" / "prompt_formats_parity.json"
VERSION_BY_KEY = {"raw": PROMPT_VERSION_RAW, "spaced": PROMPT_VERSION_SPACED}


def _dna(rnd: random.Random, n: int) -> str:
    return "".join(rnd.choice("ACGT") for _ in range(n))


def cases() -> list[dict]:
    rnd = random.Random(20261127)
    normal = _dna(rnd, 70)
    with_n = normal[:30] + "N" + normal[31:55] + "NN" + normal[57:]
    lower = _dna(rnd, 70).lower()
    items: list[tuple[str, str, str]] = [
        ("normal_70", "a typical 70 bp window", normal),
        ("tata_like_70", "GC-rich window with a TATA box", "GGCGCGCCCGGCCCGGCGCCCTATAAAAGGCGCGGGCCGGCGCGGGCCCGCGCGGGGCCCGGGCGCGCGC"),
        ("n_containing_70", "70 bp with N bases (single and double)", with_n),
        ("all_n_70", "70 N", "N" * 70),
        ("lowercase_70", "lowercase input exactly as given: the builders do NOT uppercase (the app does, before building)", lower),
        ("uppercased_lowercase_70", "what the app builds from lowercase_70 after normalizeSequence", lower.upper()),
        ("one_bp", "1 bp", "A"),
        ("two_bp", "2 bp", "AC"),
        ("empty", "empty string (never reaches the model; builders must still agree)", ""),
        ("random_2000", "2,000 bp maximum length", _dna(rnd, 2000)),
        ("polyA_2000", "2,000 bp poly-A", "A" * 2000),
        ("acgt_x500", "2,000 bp repeat", "ACGT" * 500),
        ("long_71", "71 bp (off by one from the training length)", _dna(rnd, 71)),
        ("template_placeholder", "looks like the template placeholder", "{sequence}"),
        ("template_braces", "format-string metacharacters", "{0}{}{{x}}%s%d"),
        ("template_label_line", "contains a newline and the answer-line text", "ACGT\nLabel:"),
        ("template_full_line", "contains the whole 'Sequence:' line", "Sequence: ACGT\nLabel:"),
        ("template_task_line", "contains the task header", "Task: classify a 70 bp human DNA sequence."),
        ("js_replace_specials", "JavaScript String.replace special patterns", "$& $1 $` $' $$ AC$&GT"),
        ("whitespace", "tab, space, CRLF inside (prompt is built verbatim)", "AC GT\tAC\r\nGT"),
        ("already_spaced", "input that is already spaced (spaced prompt triple-spaces it: no de-duplication)", "A C G T"),
        ("unicode_bmp", "non-ASCII BMP characters", "ACGT é中"),
        ("unicode_astral", "non-BMP code point (JS code unit vs Python code point)", "AC\U0001f9ecGT"),
        ("lone_surrogate", "lone surrogate code point", "AC\ud800GT"),
        ("punctuation", "mixed punctuation", "AAAAA$&CCC"),
    ]
    out = []
    for name, note, seq in items:
        prompts = {k: build_prompt(seq, v) for k, v in VERSION_BY_KEY.items()}
        # Cross-check against exactly what score_split_variant.py / score_gguf_variant.py feed the model.
        assert prompts["raw"] == build_prompt(format_sequence(seq, "raw")), name
        assert prompts["spaced"] == build_prompt(format_sequence(seq, "spaced")), name
        out.append({"name": name, "note": note, "sequence": seq, "prompts": prompts})
    return out


def document() -> dict:
    return {"generator": "scripts/gen_prompt_fixture.py", "versions": VERSION_BY_KEY, "cases": cases()}


def render() -> str:
    return json.dumps(document(), indent=1, ensure_ascii=True) + "\n"


def main() -> int:
    text = render()
    if "--check" in sys.argv:
        ok = OUT.exists() and OUT.read_text(encoding="utf-8") == text
        print("fixture up to date" if ok else f"fixture OUT OF DATE: run python scripts/gen_prompt_fixture.py ({OUT})")
        return 0 if ok else 1
    OUT.write_text(text, encoding="utf-8", newline="\n")
    print(f"wrote {len(cases())} cases to {OUT}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
