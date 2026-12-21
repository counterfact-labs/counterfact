"""
verify.py — confirm a fix actually moved the attribution.

Counterfactual diagnosis attributes a failure to an agent. After you edit that
agent and re-run cf_diagnose.py to produce a second report, this script compares
the two and tells you whether the fix did what it was supposed to:

  - baseline quality went UP
  - the named agent's negative drag shrank, or baseline weak classifier scores
    improved for a positive culprit, or the candidate reports no failure
  - no other agent's contribution got dramatically worse (regression check)

Usage:
    python verify.py --baseline report.json --candidate report_after.json --agent summarizer

Exit code 0 if the fix is an improvement on the headline metrics, 1 otherwise.
This is a heuristic gate, not proof — read the deltas it prints.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path


def _load(path: str) -> dict:
    try:
        return json.loads(Path(path).read_text())
    except FileNotFoundError:
        print(f"error: report not found: {path}", file=sys.stderr)
        sys.exit(2)
    except json.JSONDecodeError as e:
        print(f"error: {path} is not valid JSON: {e}", file=sys.stderr)
        sys.exit(2)


def _blamed_agent(report: dict) -> str | None:
    """The agent to hold responsible — i.e. the one we'd try to fix.

    Prefer the most-NEGATIVE Shapley contributor: a negative value means the agent
    actively hurts quality (the pipeline does better without it), which is the
    clearest culprit signal. Only fall back to `dominant_agent` (largest magnitude,
    often an essential/positive agent) or the least-positive agent when nothing is
    negative.
    """
    shap = report.get("shapley_values") or {}
    if shap:
        agent, value = min(shap.items(), key=lambda kv: kv[1])
        if value < 0:
            return agent
    dom = (report.get("classification") or {}).get("dominant_agent")
    if dom:
        return dom
    return min(shap.items(), key=lambda kv: kv[1])[0] if shap else None


def _baseline_classifier_scores(report: dict) -> dict[str, float]:
    """Average raw classifier scores from unperturbed runs in report JSON."""
    scores: dict[str, list[float]] = {}
    for run in report.get("simulation_details") or []:
        if run.get("is_baseline"):
            for result in run.get("classifier_results") or []:
                if result.get("score") is not None:
                    scores.setdefault(result["name"], []).append(result["score"])
    return {name: sum(values) / len(values) for name, values in scores.items()}


def _classifier_movement(base: dict, cand: dict, agent: str) -> bool | None:
    """Require a raw score gain on a baseline weakness, with no loss on others.

    Per-classifier attribution shares are normalized separately in each report;
    LOO also uses the opposite sign to Shapley. Neither compares raw quality.
    """
    before = _baseline_classifier_scores(base)
    after = _baseline_classifier_scores(cand)
    # Older reports omit the quality gate; use diagnostics' default of 0.8 then.
    gate = base.get("quality_gate", (base.get("simulation_results_summary") or {}).get("quality_gate", 0.8))
    weak = (base.get("classification") or {}).get("failing_classifiers") or [
        name for name, score in before.items() if score < gate
    ]
    if not weak or any(name not in before or name not in after for name in weak):
        return None
    deltas = []
    for classifier in weak:
        print(f"  {classifier} baseline score ({agent} fix): {before[classifier]:.3f} -> {after[classifier]:.3f}")
        deltas.append(after[classifier] - before[classifier])
    return all(d >= 0 for d in deltas) and any(d > 0 for d in deltas)


def main() -> None:
    p = argparse.ArgumentParser(description="Compare two counterfact diagnose reports.")
    p.add_argument("--baseline", required=True, help="diagnose report JSON from before the fix")
    p.add_argument("--candidate", required=True, help="diagnose report JSON from after the fix")
    p.add_argument("--agent", help="culprit named during diagnosis; overrides the automatic pick")
    args = p.parse_args()

    base, cand = _load(args.baseline), _load(args.candidate)

    bq_before = base.get("baseline_quality", 0.0)
    bq_after = cand.get("baseline_quality", 0.0)
    dq = bq_after - bq_before

    agent = args.agent if args.agent is not None else _blamed_agent(base)
    sb = base.get("shapley_values") or {}
    sc = cand.get("shapley_values") or {}
    shap_before = sb.get(agent, 0.0) if agent else 0.0
    shap_after = sc.get(agent, 0.0) if agent else 0.0
    # "Improved" = contribution moved toward zero from a negative drag.
    drag_reduced = abs(shap_after) < abs(shap_before) if shap_before < 0 else True

    print("=" * 64)
    print("COUNTERFACT FIX VERIFICATION")
    print("=" * 64)
    print(f"Blamed agent (baseline):  {agent}")
    if args.agent is None:
        print("Automatic pick; this may not be the named culprit. Use --agent to select it.")
    print(f"Baseline quality:         {bq_before:.3f} -> {bq_after:.3f}  ({dq:+.3f})")
    before_text = f"{shap_before:+.3f}" if agent in sb else "missing"
    after_text = f"{shap_after:+.3f}" if agent in sc else "missing"
    print(f"{agent} Shapley:          {before_text} -> {after_text}")
    print(f"Failure type:             "
          f"{(base.get('classification') or {}).get('failure_type')} -> "
          f"{(cand.get('classification') or {}).get('failure_type')}")

    movement: bool | None = drag_reduced
    if args.agent is not None:
        if agent is None or agent not in sb:
            movement = None
        elif (cand.get("attribution_method") == "quality_gate"
              or (cand.get("classification") or {}).get("failure_type") == "no_failure"):
            movement = True
            print(f"  {agent}'s movement resolved: candidate reports quality_gate or no_failure.")
        elif shap_before >= 0:
            movement = _classifier_movement(base, cand, agent)
        elif agent not in sc:
            movement = None

    # Regression check: did any agent get a much worse drag than before?
    regressions = []
    for a in set(sb) | set(sc):
        before, after = sb.get(a, 0.0), sc.get(a, 0.0)
        if after < before - 0.1 and after < 0:  # got materially more negative
            regressions.append((a, before, after))
    if regressions:
        print("\nPossible new regressions (agent: before -> after):")
        for a, before, after in regressions:
            print(f"  ! {a}: {before:+.3f} -> {after:+.3f}")

    quality_up = dq > 0.01
    improved = quality_up and movement is True and not regressions

    print("\nVerdict:", "IMPROVED ✓" if improved else "NOT CLEARLY IMPROVED ✗")
    if not improved:
        if not quality_up:
            print("  - baseline quality did not rise meaningfully")
        if movement is None:
            print(f"  - {agent}'s movement cannot be judged; baseline classifier scores or agent attribution are missing")
        elif not movement and shap_before >= 0:
            print(f"  - {agent}'s baseline weak classifier scores did not improve")
        elif not movement:
            print(f"  - {agent}'s negative contribution did not shrink")
        if regressions:
            print("  - another agent regressed; the fix may have shifted the problem")
    print("=" * 64)
    sys.exit(0 if improved else 1)


if __name__ == "__main__":
    main()
