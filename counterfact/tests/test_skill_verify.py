"""Exercise the verification CLI with deterministic attribution reports."""

import json
import subprocess
import sys
from pathlib import Path

import pytest

_VERIFY = Path(__file__).resolve().parents[2] / "skills/counterfact-debugger/scripts/verify.py"


@pytest.fixture
def reports():
    base = {
        "baseline_quality": 0.25,
        "shapley_values": {"summarizer": 0.784, "retriever": -0.112},
        "classification": {
            "dominant_agent": "summarizer",
            "failing_classifiers": ["grounding", "relevance"],
        },
        "per_classifier_shapley": {
            "grounding": {"summarizer": -0.3},
            "relevance": {"summarizer": 0.2},
            "format": {"summarizer": 0.9},
        },
    }
    cand = json.loads(json.dumps(base))
    cand["baseline_quality"] = 0.65
    cand["shapley_values"]["retriever"] = -0.05
    return base, cand


def _verify(tmp_path, base, cand, agent=None):
    args = [sys.executable, str(_VERIFY)]
    for flag, report in (("baseline", base), ("candidate", cand)):
        path = tmp_path / f"{flag}.json"
        path.write_text(json.dumps(report))
        args.extend([f"--{flag}", str(path)])
    if agent is not None:
        args.extend(["--agent", agent])
    return subprocess.run(args, capture_output=True, text=True)


@pytest.mark.parametrize("grounding,relevance", [(-0.3, 0.2), (-0.4, 0.1), (-0.1, 0.1)])
def test_positive_culprit_requires_improvement_on_baseline_failures(tmp_path, reports, grounding, relevance):
    base, cand = reports
    cand["per_classifier_shapley"]["grounding"]["summarizer"] = grounding
    cand["per_classifier_shapley"]["relevance"]["summarizer"] = relevance
    proc = _verify(tmp_path, base, cand, "summarizer")
    assert proc.returncode == 1, proc.stdout + proc.stderr
    assert "Verdict: NOT CLEARLY IMPROVED" in proc.stdout
    assert "failing classifiers did not improve" in proc.stdout


def test_agent_overrides_default_pick_and_uses_only_baseline_failures(tmp_path, reports):
    base, cand = reports
    # The default retriever's drag stays unchanged; only the named culprit improves.
    cand["shapley_values"]["retriever"] = -0.112
    cand["classification"]["failing_classifiers"] = []
    cand["per_classifier_shapley"]["grounding"]["summarizer"] = 0.1
    cand["per_classifier_shapley"]["format"]["summarizer"] = 0.1
    proc = _verify(tmp_path, base, cand, "summarizer")
    assert proc.returncode == 0, proc.stdout + proc.stderr
    assert "Blamed agent (baseline):  summarizer" in proc.stdout
    assert "grounding" in proc.stdout
    assert "relevance" in proc.stdout
    assert "Verdict: IMPROVED" in proc.stdout


@pytest.mark.parametrize("missing", ["baseline", "candidate", "agent", "failures", "shapley"])
def test_missing_named_agent_evidence_cannot_establish_improvement(tmp_path, reports, missing):
    base, cand = reports
    if missing == "baseline":
        base.pop("per_classifier_shapley")
    elif missing == "candidate":
        cand.pop("per_classifier_shapley")
    elif missing == "agent":
        cand["per_classifier_shapley"]["relevance"].pop("summarizer")
    elif missing == "failures":
        base["classification"].pop("failing_classifiers")
    else:
        cand["shapley_values"].pop("summarizer")
    proc = _verify(tmp_path, base, cand, "summarizer")
    assert proc.returncode == 1, proc.stdout + proc.stderr
    assert "summarizer's movement cannot be judged" in proc.stdout
    assert "Verdict: NOT CLEARLY IMPROVED" in proc.stdout


def test_default_selection_is_preserved_and_identified(tmp_path, reports):
    proc = _verify(tmp_path, *reports)
    assert proc.returncode == 0, proc.stdout + proc.stderr
    assert "Blamed agent (baseline):  retriever" in proc.stdout
    assert "may not be the named culprit" in proc.stdout


def test_explicit_negative_agent_still_requires_drag_to_shrink(tmp_path, reports):
    base, cand = reports
    cand["shapley_values"]["retriever"] = -0.112
    proc = _verify(tmp_path, base, cand, "retriever")
    assert proc.returncode == 1, proc.stdout + proc.stderr
    assert "retriever's negative contribution did not shrink" in proc.stdout


def test_unknown_named_agent_cannot_establish_improvement(tmp_path, reports):
    proc = _verify(tmp_path, *reports, agent="typo")
    assert proc.returncode == 1, proc.stdout + proc.stderr
    assert "typo's movement cannot be judged" in proc.stdout
