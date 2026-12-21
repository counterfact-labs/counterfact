"""Run the documented shell examples with local gh/tmux stand-ins."""

import os
import re
import subprocess
from pathlib import Path

import pytest

_DOC = Path(__file__).resolve().parents[2] / "skills/running-a-team-of-coding-agents/reference/supervisor.md"


@pytest.fixture
def shell_env(tmp_path):
    (tmp_path / "agent-runs").mkdir()
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    calls = tmp_path / "calls"
    stubs = {
        "gh": '''#!/usr/bin/env python3
import os
import sys
from pathlib import Path
args = sys.argv[1:]
ticks = Path(os.environ["TICKS"])
tick = int(ticks.read_text()) if ticks.exists() else 0
delayed = tick > 0
if args[:2] == ["pr", "checks"]:
    checks = os.environ.get("CHECKS_AFTER" if delayed else "CHECKS", os.environ.get("CHECKS", "pass"))
    if "CHECKS_BY_TICK" in os.environ:
        sequence = os.environ["CHECKS_BY_TICK"].split("|")
        checks = sequence[min(tick, len(sequence) - 1)]
    query = args[args.index("-q") + 1]
    if "all(" in query:
        print(str(bool(checks) and all(c in ("pass", "skipping") for c in checks.split(","))).lower())
    else:
        print(checks)
elif args[:2] == ["pr", "view"]:
    assert args[args.index("--json") + 1] == "labels"
    assert "human-approved" in args[args.index("-q") + 1]
    print(os.environ.get("APPROVED_AFTER" if delayed else "APPROVED", os.environ.get("APPROVED", "false")))
elif args[:2] == ["pr", "merge"]:
    with Path(os.environ["CALLS"]).open("a") as out:
        out.write("merge\\n")
else:
    raise SystemExit(f"Unexpected gh command: {args}")
''',
        "tmux": '#!/bin/sh\necho watcher >> "$CALLS"\nprintf "%s\\n" "$@" > "$WATCHER_ARGS"\n',
        "sleep": '''#!/bin/sh
[ "$1" = 600 ] || exit 2
n=$(cat "$TICKS" 2>/dev/null || echo 0)
echo $((n+1)) > "$TICKS"
if [ "$((n+1))" = "${FIX_REVIEW_AT_TICK:-}" ]; then
  printf 'VERDICT: FIX\\n' > "$STATE/review-r10.md"
fi
''',
    }
    for name, text in stubs.items():
        path = bin_dir / name
        path.write_text(text)
        path.chmod(0o755)
    env = dict(
        os.environ, HOME=str(tmp_path), PATH=f"{bin_dir}:{os.environ['PATH']}",
        CALLS=str(calls), TICKS=str(tmp_path / "ticks"),
        WATCHER_ARGS=str(tmp_path / "watcher-args"),
    )
    return env, calls


def _sketch(tmp_path, shell_env, reviews, attempts=0, checks="pass"):
    env, calls = shell_env
    root = tmp_path / "agent-runs"
    state = root / "tracks/example/state"
    state.mkdir(parents=True)
    (state / "pr-url").write_text("https://example.test/pull/1")
    (state / "attempts").write_text(str(attempts))
    for name, verdict in reviews.items():
        (state / name).write_text(verdict)
    (root / "fix-round.sh").write_text('echo fix >> "$CALLS"\n')
    script = re.findall(r"```bash\n(.*?)```", _DOC.read_text(), re.S)[0]
    # Run exactly one supervisor pass; all example commands stay intact.
    script = script.replace("while :; do", "for _ in 1; do")
    proc = subprocess.run(["bash", "-c", script], env=dict(env, CHECKS=checks), capture_output=True, text=True)
    assert proc.returncode == 0, proc.stdout + proc.stderr
    return state, calls.read_text() if calls.exists() else ""


@pytest.mark.parametrize("latest", [None, "VERDICT: FIX\n", "Looks fine\n", "Notes\nVERDICT: PASS\n"])
def test_green_checks_require_latest_review_pass(tmp_path, shell_env, latest):
    reviews = {"review-r2.md": "VERDICT: PASS\n"} if latest is not None else {}
    if latest is not None:
        reviews["review-r10.md"] = latest
    _, calls = _sketch(tmp_path, shell_env, reviews)
    assert "watcher" not in calls


def test_green_checks_and_latest_review_pass_start_watcher(tmp_path, shell_env):
    state, calls = _sketch(tmp_path, shell_env, {"review-r2.md": "VERDICT: FIX\n", "review-r10.md": "VERDICT: PASS\n"})
    assert calls == "watcher\n"
    command = Path(shell_env[0]["WATCHER_ARGS"]).read_text().splitlines()[-1]
    # Execute the launcher's command too, so a missing state argument is caught.
    root = tmp_path / "agent-runs"
    watcher = re.findall(r"```bash\n(.*?)```", _DOC.read_text(), re.S)[1]
    (root / "merge-on-green.sh").write_text(watcher)
    proc = subprocess.run(
        ["bash", "-c", command], env=dict(shell_env[0], APPROVED="true"),
        capture_output=True, text=True, timeout=30,
    )
    assert proc.returncode == 0, proc.stdout + proc.stderr
    assert (state / "merge-watcher").exists()
    assert shell_env[1].read_text() == "watcher\nmerge\n"


@pytest.mark.parametrize("attempts,blocked", [(1, False), (2, True)])
def test_two_failed_rounds_block_and_request_consolidation(tmp_path, shell_env, attempts, blocked):
    state, calls = _sketch(tmp_path, shell_env, {}, attempts=attempts, checks="fail")
    assert (state / "BLOCKED").exists() == blocked
    if blocked:
        note = (state / "BLOCKED").read_text().lower()
        assert "consolidat" in note and "one owner" in note
        assert "fix" not in calls
    else:
        assert calls == "fix\n"
        assert (state / "attempts").read_text().strip() == "2"


@pytest.mark.parametrize("attempts,blocked", [(0, False), (1, False), (2, True)])
def test_green_ci_with_fix_review_uses_the_same_round_limit(tmp_path, shell_env, attempts, blocked):
    state, calls = _sketch(
        tmp_path, shell_env, {"review-r10.md": "VERDICT: FIX\n"}, attempts=attempts,
    )
    assert (state / "BLOCKED").exists() == blocked
    assert "watcher" not in calls
    if blocked:
        assert "fix" not in calls
        assert "one owner" in (state / "BLOCKED").read_text()
    else:
        assert calls == "fix\n"
        assert (state / "attempts").read_text().strip() == str(attempts + 1)


@pytest.mark.parametrize("verdict", ["", "Looks fine\n", "VERDICT: MAYBE\n", "Notes\nVERDICT: PASS\n"])
@pytest.mark.parametrize("attempts", [0, 1, 2])
def test_malformed_latest_review_is_a_failed_round(tmp_path, shell_env, verdict, attempts):
    state, calls = _sketch(
        tmp_path, shell_env, {"review-r2.md": "VERDICT: PASS\n", "review-r10.md": verdict}, attempts=attempts,
    )
    assert "watcher" not in calls
    if attempts == 2:
        assert (state / "BLOCKED").exists()
        assert "one owner" in (state / "BLOCKED").read_text()
        assert calls == ""
    else:
        assert calls == "fix\n"
        assert (state / "attempts").read_text().strip() == str(attempts + 1)


@pytest.mark.parametrize("attempts", [0, 2])
def test_no_review_yet_waits_even_with_green_ci(tmp_path, shell_env, attempts):
    state, calls = _sketch(tmp_path, shell_env, {}, attempts=attempts)
    assert calls == ""
    assert not (state / "BLOCKED").exists()
    assert (state / "attempts").read_text() == str(attempts)


def _review_state(tmp_path, verdict="VERDICT: PASS\n"):
    state = tmp_path / "review-state"
    state.mkdir()
    (state / "review-r2.md").write_text(verdict)
    return state


@pytest.mark.parametrize("checks,approved,merged", [
    ("pass", "false", False),
    ("fail", "true", False),
    ("pending", "true", False),
    ("", "true", False),
    ("pass", "true", True),
    ("pass,skipping", "true", True),
])
def test_merge_requires_checks_and_approval_in_the_merge_command(tmp_path, shell_env, checks, approved, merged):
    env, calls = shell_env
    state = _review_state(tmp_path)
    script = re.findall(r"```bash\n(.*?)```", _DOC.read_text(), re.S)[1]
    subprocess.run(
        ["bash", "-o", "pipefail", "-c", script, "merge-on-green.sh", "https://example.test/pull/1", str(state)],
        env=dict(env, CHECKS=checks, APPROVED=approved), capture_output=True, text=True,
    )
    assert calls.exists() == merged


@pytest.mark.parametrize("checks,checks_after", [("pass", "pass"), ("pending", "pass")])
def test_watcher_waits_for_later_approval_and_green_checks(tmp_path, shell_env, checks, checks_after):
    env, calls = shell_env
    state = _review_state(tmp_path)
    script = re.findall(r"```bash\n(.*?)```", _DOC.read_text(), re.S)[1]
    proc = subprocess.run(
        ["bash", "-o", "pipefail", "-c", script, "merge-on-green.sh", "https://example.test/pull/1", str(state)],
        env=dict(env, CHECKS=checks, CHECKS_AFTER=checks_after, APPROVED="false", APPROVED_AFTER="true"),
        capture_output=True, text=True, timeout=30,
    )
    assert proc.returncode == 0, proc.stdout + proc.stderr
    assert calls.read_text() == "merge\n"
    assert Path(env["TICKS"]).read_text().strip() == "1"


@pytest.mark.parametrize("checks_after,approved_after", [("fail", "true"), ("pass", "false")])
def test_watcher_rechecks_until_cap_then_notes_timeout(tmp_path, shell_env, checks_after, approved_after):
    env, calls = shell_env
    state = _review_state(tmp_path)
    script = re.findall(r"```bash\n(.*?)```", _DOC.read_text(), re.S)[1]
    proc = subprocess.run(
        ["bash", "-o", "pipefail", "-c", script, "merge-on-green.sh", "https://example.test/pull/1", str(state)],
        env=dict(env, CHECKS="pass", CHECKS_AFTER=checks_after, APPROVED="false", APPROVED_AFTER=approved_after),
        capture_output=True, text=True, timeout=30,
    )
    assert proc.returncode != 0
    assert not calls.exists()
    assert "timed out" in (proc.stdout + proc.stderr).lower()
    progress = tmp_path / "agent-runs/progress.log"
    assert progress.exists(), "The timeout note must survive the detached watcher exiting"
    assert "timed out" in progress.read_text().lower()
    # The actual example polls every ten minutes and stops after 24 hours.
    assert int(Path(env["TICKS"]).read_text()) == 144


@pytest.mark.parametrize("latest", [None, "VERDICT: FIX\n", "VERDICT: MAYBE\n", "Notes\nVERDICT: PASS\n"])
def test_watcher_requires_latest_review_pass_even_with_green_ci_and_approval(tmp_path, shell_env, latest):
    env, calls = shell_env
    state = _review_state(tmp_path)
    if latest is None:
        (state / "review-r2.md").unlink()
    else:
        (state / "review-r10.md").write_text(latest)
    script = re.findall(r"```bash\n(.*?)```", _DOC.read_text(), re.S)[1]
    proc = subprocess.run(
        ["bash", "-c", script, "merge-on-green.sh", "https://example.test/pull/1", str(state)],
        env=dict(env, CHECKS="pass", APPROVED="true"), capture_output=True, text=True, timeout=30,
    )
    assert proc.returncode == 1, proc.stdout + proc.stderr
    assert not calls.exists()


def test_watcher_rechecks_review_after_ci_fix_under_existing_approval(tmp_path, shell_env):
    env, calls = shell_env
    state = _review_state(tmp_path)
    script = re.findall(r"```bash\n(.*?)```", _DOC.read_text(), re.S)[1]
    proc = subprocess.run(
        ["bash", "-c", script, "merge-on-green.sh", "https://example.test/pull/1", str(state)],
        env=dict(
            env, STATE=str(state), CHECKS_BY_TICK="pass|fail|pass", APPROVED="false", APPROVED_AFTER="true",
            FIX_REVIEW_AT_TICK="2",
        ),
        capture_output=True, text=True, timeout=30,
    )
    assert proc.returncode == 1, proc.stdout + proc.stderr
    assert (state / "review-r10.md").read_text() == "VERDICT: FIX\n"
    assert not calls.exists(), "A new FIX review must invalidate the earlier PASS despite green CI and approval"
    assert int(Path(env["TICKS"]).read_text()) == 144
