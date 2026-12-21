"""Exercise the verification CLI with deterministic attribution reports."""

import json
import subprocess
import sys
from pathlib import Path

import pytest

from counterfact.diagnostics import DiagnosticReport, _make_no_failure_classification
from counterfact.types import ClassifierResult, SimulationResult

_VERIFY = Path(__file__).resolve().parents[2] / "skills/counterfact-debugger/scripts/verify.py"


def _simulation(scores, *, is_baseline=True):
    return SimulationResult(
        simulation_id=0,
        perturbation=None,
        quality_score=0.3,
        classifier_results=[ClassifierResult(name, score, "fixture") for name, score in scores.items()],
        is_baseline=is_baseline,
    ).to_dict()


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
        "simulation_details": [_simulation({"grounding": 0.2, "relevance": 0.4, "format": 0.95})],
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


@pytest.mark.parametrize("grounding,relevance", [(0.2, 0.4), (0.1, 0.3), (0.4, 0.3)])
def test_positive_culprit_requires_improvement_on_baseline_failures(tmp_path, reports, grounding, relevance):
    base, cand = reports
    cand["simulation_details"] = [_simulation({"grounding": grounding, "relevance": relevance})]
    proc = _verify(tmp_path, base, cand, "summarizer")
    assert proc.returncode == 1, proc.stdout + proc.stderr
    assert "Verdict: NOT CLEARLY IMPROVED" in proc.stdout
    assert "weak classifier scores did not improve" in proc.stdout


def test_agent_overrides_default_pick_and_uses_only_baseline_failures(tmp_path, reports):
    base, cand = reports
    # The default retriever's drag stays unchanged; only the named culprit improves.
    cand["shapley_values"]["retriever"] = -0.112
    cand["classification"]["failing_classifiers"] = []
    cand["simulation_details"] = [_simulation({"grounding": 0.5, "relevance": 0.4, "format": 0.85})]
    proc = _verify(tmp_path, base, cand, "summarizer")
    assert proc.returncode == 0, proc.stdout + proc.stderr
    assert "Blamed agent (baseline):  summarizer" in proc.stdout
    assert "grounding" in proc.stdout
    assert "relevance" in proc.stdout
    assert "Verdict: IMPROVED" in proc.stdout


@pytest.mark.parametrize("missing", ["baseline", "candidate", "classifier", "shapley"])
def test_missing_named_agent_evidence_cannot_establish_improvement(tmp_path, reports, missing):
    base, cand = reports
    if missing == "baseline":
        base.pop("simulation_details")
    elif missing == "candidate":
        cand.pop("simulation_details")
    elif missing == "classifier":
        cand["simulation_details"][0]["classifier_results"].pop(1)
    else:
        base["shapley_values"].pop("summarizer")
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


@pytest.mark.parametrize("sign", [0.8, -0.8])
@pytest.mark.parametrize("signal", ["both", "quality_gate", "no_failure"])
def test_successful_report_resolves_either_culprit_sign(tmp_path, reports, sign, signal):
    base, _ = reports
    base["baseline_quality"] = 0.3
    base["shapley_values"]["summarizer"] = sign
    runs = [SimulationResult(
        simulation_id=0, perturbation=None, quality_score=0.9, is_baseline=True,
        classifier_results=[ClassifierResult("grounding", 0.9, "fixed")],
    )]
    cand = DiagnosticReport(
        query="fixture", domain="test", baseline_quality=0.9,
        shapley_values={"summarizer": 0.0, "retriever": 0.0}, per_classifier_shapley={},
        classification=_make_no_failure_classification(0.9, runs),
        recommendations=[], evaluations=[], num_simulations=1, simulation_results=runs,
        simulation_results_summary={"baseline_runs": 1, "quality_gate_passed": True},
        attribution_method="quality_gate",
    ).to_dict()
    if signal == "quality_gate":
        cand["classification"]["failure_type"] = "local"
    elif signal == "no_failure":
        cand["attribution_method"] = "shapley"
    proc = _verify(tmp_path, base, cand, "summarizer")
    assert proc.returncode == 0, proc.stdout + proc.stderr
    assert "movement resolved" in proc.stdout
    assert "cannot be judged" not in proc.stdout


@pytest.mark.parametrize("quality,regression", [(0.25, False), (0.9, True)])
def test_success_signal_still_requires_quality_gain_and_no_regression(tmp_path, reports, quality, regression):
    base, cand = reports
    cand.update(baseline_quality=quality, attribution_method="quality_gate", per_classifier_shapley={})
    cand["shapley_values"] = {"summarizer": 0.0, "retriever": -0.4 if regression else 0.0}
    proc = _verify(tmp_path, base, cand, "summarizer")
    assert proc.returncode == 1, proc.stdout + proc.stderr
    reason = "another agent regressed" if regression else "did not rise meaningfully"
    assert reason in proc.stdout


@pytest.mark.parametrize("failure_list", [[], None])
def test_no_failing_classifiers_uses_scores_below_quality_gate(tmp_path, reports, failure_list):
    base, cand = reports
    if failure_list is None:
        base["classification"].pop("failing_classifiers")
    else:
        base["classification"]["failing_classifiers"] = failure_list
    base["simulation_details"] = [_simulation({"grounding": 0.6, "relevance": 0.7, "format": 0.9})]
    cand["simulation_details"] = [_simulation({"grounding": 0.7, "relevance": 0.75, "format": 0.85})]
    proc = _verify(tmp_path, base, cand, "summarizer")
    assert proc.returncode == 0, proc.stdout + proc.stderr
    assert "grounding" in proc.stdout and "relevance" in proc.stdout


@pytest.mark.parametrize("location", ["quality_gate", "simulation_results_summary"])
@pytest.mark.parametrize("gate,expected_code", [(0.6, 0), (0.9, 1)])
def test_fallback_weak_classifiers_use_the_recorded_baseline_quality_gate(
    tmp_path, reports, location, gate, expected_code,
):
    base, cand = reports
    base["classification"]["failing_classifiers"] = []
    if location == "quality_gate":
        base["quality_gate"] = gate
    else:
        base["simulation_results_summary"] = {"quality_gate": gate}
    # The baseline's gate defines weaknesses, even if the candidate changed it.
    cand["quality_gate"] = 0.8
    base["simulation_details"] = [_simulation({"grounding": 0.5, "relevance": 0.85})]
    cand["simulation_details"] = [_simulation({"grounding": 0.6, "relevance": 0.8})]
    proc = _verify(tmp_path, base, cand, "summarizer")
    assert proc.returncode == expected_code, proc.stdout + proc.stderr
    assert ("relevance baseline score" in proc.stdout) == (gate == 0.9)


@pytest.mark.parametrize("method", ["shapley", "loo", "loo_approx"])
@pytest.mark.parametrize("score,share,improved", [(0.2, 0.8, False), (0.5, -0.8, True)])
def test_raw_scores_decide_regardless_of_normalized_shares_or_loo_sign(
    tmp_path, reports, method, score, share, improved,
):
    base, cand = reports
    base["attribution_method"] = cand["attribution_method"] = method
    cand["per_classifier_shapley"]["grounding"]["summarizer"] = share
    cand["simulation_details"] = [_simulation({"grounding": score, "relevance": 0.4})]
    proc = _verify(tmp_path, base, cand, "summarizer")
    assert proc.returncode == (0 if improved else 1), proc.stdout + proc.stderr


def test_baseline_scores_are_averaged_and_perturbations_excluded(tmp_path, reports):
    base, cand = reports
    base["simulation_details"] = [
        _simulation({"grounding": 0.1, "relevance": 0.3}),
        _simulation({"grounding": 0.3, "relevance": 0.5}),
        _simulation({"grounding": 1.0, "relevance": 1.0}, is_baseline=False),
    ]
    cand["simulation_details"] = [
        _simulation({"grounding": 0.1, "relevance": 0.3}),
        _simulation({"grounding": 0.5, "relevance": 0.5}),
        _simulation({"grounding": 0.0, "relevance": 0.0}, is_baseline=False),
    ]
    proc = _verify(tmp_path, base, cand, "summarizer")
    assert proc.returncode == 0, proc.stdout + proc.stderr
    assert "0.200 -> 0.300" in proc.stdout


def test_positive_culprit_can_use_scores_without_per_classifier_or_candidate_attribution(tmp_path, reports):
    base, cand = reports
    base.pop("per_classifier_shapley")
    cand.pop("per_classifier_shapley")
    cand.pop("shapley_values")
    cand["simulation_details"] = [_simulation({"grounding": 0.5, "relevance": 0.4})]
    proc = _verify(tmp_path, base, cand, "summarizer")
    assert proc.returncode == 0, proc.stdout + proc.stderr
