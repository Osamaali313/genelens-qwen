"""Prompt versions: raw (shipped run1) and spaced (v2-spaced).  A one-character drift silently destroys accuracy.

    PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 python -m pytest ml/tests ml/training
"""
import importlib.util
import json
import random
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "ml"))
sys.path.insert(0, str(ROOT / "ml" / "training"))

from genelens import prompts  # noqa: E402
from genelens.prompts import (  # noqa: E402
    PROMPT_TEMPLATE, PROMPT_VERSION, PROMPT_VERSION_RAW, PROMPT_VERSION_SPACED, PROMPT_VERSIONS, build_prompt,
)
from seqformat import format_sequence  # noqa: E402

FIXTURE = ROOT / "desktop" / "tests" / "fixtures" / "prompt_formats_parity.json"
OLD_FIXTURE = ROOT / "desktop" / "tests" / "fixtures" / "prompt_parity.json"


def _gen():
    spec = importlib.util.spec_from_file_location("gen_prompt_fixture", ROOT / "scripts" / "gen_prompt_fixture.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_raw_is_unchanged():
    assert PROMPT_VERSION == "genelens-prompt-v2-raw" == PROMPT_VERSION_RAW
    assert build_prompt("ACGT") == (
        "Task: classify a 70 bp human DNA sequence. 1 = core promoter, 0 = not a core promoter.\n"
        "Research use only; not a medical diagnosis.\nSequence: ACGT\nLabel:")
    assert build_prompt("ACGT") == build_prompt("ACGT", PROMPT_VERSION_RAW) == PROMPT_TEMPLATE.format(sequence="ACGT")


def test_old_raw_fixture_still_matches():
    old = json.loads(OLD_FIXTURE.read_text(encoding="utf-8"))
    assert old["promptVersion"] == PROMPT_VERSION
    for c in old["cases"]:
        assert build_prompt(c["sequence"]) == c["prompt"]


def test_spaced_known_value():
    assert PROMPT_VERSION_SPACED == "genelens-prompt-v2-spaced"
    assert build_prompt("ACGN", PROMPT_VERSION_SPACED) == (
        "Task: classify a 70 bp human DNA sequence. 1 = core promoter, 0 = not a core promoter.\n"
        "Research use only; not a medical diagnosis.\nSequence: A C G N\nLabel:")


def test_spaced_equals_what_the_training_scripts_feed_the_model():
    """score_split_variant.py: build_prompt(format_sequence(s, 'spaced')); score_gguf_variant.py: the same lambda."""
    rnd = random.Random(7)
    for n in [0, 1, 2, 70, 71, 2000]:
        s = "".join(rnd.choice("ACGTN") for _ in range(n))
        assert build_prompt(s, PROMPT_VERSION_SPACED) == build_prompt(format_sequence(s, "spaced"))
        assert build_prompt(s, PROMPT_VERSION_RAW) == build_prompt(format_sequence(s, "raw"))


def test_spaced_shape_one_token_per_base():
    s = "ACGT" * 17 + "AC"
    p = build_prompt(s, PROMPT_VERSION_SPACED)
    line = p.split("\n")[2]
    assert line == "Sequence: " + " ".join(s) and line.count(" ") == 1 + 69 and p.endswith("Label:")


def test_unknown_version_is_rejected_loudly():
    for bad in ["", "genelens-prompt-v2", "raw", "spaced", "genelens-prompt-v9-spaced", None]:
        with pytest.raises(ValueError):
            build_prompt("ACGT", bad)  # type: ignore[arg-type]


def test_registry_lists_both():
    assert PROMPT_VERSIONS == (PROMPT_VERSION_RAW, PROMPT_VERSION_SPACED)
    assert prompts.format_sequence_for_version("AC", PROMPT_VERSION_SPACED) == "A C"


def test_fixture_is_exactly_what_python_produces():
    gen = _gen()
    assert FIXTURE.read_text(encoding="utf-8") == gen.render(), "run: python scripts/gen_prompt_fixture.py"


def test_make_model_manifest_matches_the_app_schema(tmp_path):
    """desktop/src/main/model-manifest.ts SidecarManifest: promptVersion, quant, baseModel, sha256 (64 hex), createdAt (ISO-8601)."""
    import hashlib
    import re

    spec = importlib.util.spec_from_file_location("make_model_manifest", ROOT / "scripts" / "make_model_manifest.py")
    mm = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mm)
    g = tmp_path / "genelens-qwen3-4b-promoter-v2-spaced-Q5_K_M.gguf"
    g.write_bytes(b"GGUF" + bytes(range(64)))
    doc = mm.build_manifest(g, PROMPT_VERSION_SPACED, None, mm.DEFAULT_BASE_MODEL)
    assert set(doc) == {"promptVersion", "quant", "baseModel", "sha256", "createdAt"}
    assert doc["promptVersion"] == PROMPT_VERSION_SPACED and doc["quant"] == "Q5_K_M"
    assert doc["sha256"] == hashlib.sha256(g.read_bytes()).hexdigest() and re.fullmatch(r"[0-9a-f]{64}", doc["sha256"])
    assert re.fullmatch(r"\d{4}-\d\d-\d\dT\d\d:\d\d:\d\dZ", doc["createdAt"])
    assert mm.manifest_path(g).name == "genelens-qwen3-4b-promoter-v2-spaced-Q5_K_M.manifest.json"
    with pytest.raises(ValueError):
        mm.build_manifest(g, "genelens-prompt-v9", None, "x")


def test_fixture_covers_required_cases():
    doc = json.loads(FIXTURE.read_text(encoding="utf-8"))
    by = {c["name"]: c for c in doc["cases"]}
    assert len(by["normal_70"]["sequence"]) == 70 and "N" in by["n_containing_70"]["sequence"]
    assert by["lowercase_70"]["sequence"].islower() and len(by["one_bp"]["sequence"]) == 1
    assert len(by["random_2000"]["sequence"]) == 2000
    assert any(c["name"].startswith("template_") for c in doc["cases"])
    for c in doc["cases"]:
        assert set(c["prompts"]) == {"raw", "spaced"}
