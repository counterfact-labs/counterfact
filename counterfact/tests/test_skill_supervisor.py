"""Run the documented shell examples with local gh/tmux stand-ins."""

import os
import re
import subprocess
from pathlib import Path

import pytest

_DOC = Path(__file__).resolve().parents[2] / "skills/running-a-team-of-coding-agents/reference/supervisor.md"


@pytest.fixture
def shell_env(tmp_path):
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    calls = tmp_path / "calls"
    stubs = {
        "gh": '''#!/usr/bin/env python3
import os
import sys
from pathlib import Path
args = sys.argv[1:]
if args[:2] == ["pr", "checks"]:
    checks = os.environ.get("CHECKS", "pass")
    query = args[args.index("-q") + 1]
    if "all(" in query:
        print(str(bool(checks) and all(c in ("pass", "skipping") for c in checks.split(","))).lower())
    else:
        print(checks)
elif args[:2] == ["pr", "view"]:
    assert args[args.index("--json") + 1] == "labels"
    assert "human-approved" in args[args.index("-q") + 1]
    print(os.environ.get("APPROVED", "false"))
elif args[:2] == ["pr", "merge"]:
    with Path(os.environ["CALLS"]).open("a") as out:
        out.write("merge\\n")
else:
    raise SystemExit(f"Unexpected gh command: {args}")
''',
        "tmux": '#!/bin/sh\necho watcher >> "$CALLS"\n',
        "sleep": "#!/bin/sh\nexit 0\n",
    }
    for name, text in stubs.items():
        path = bin_dir / name
        path.write_text(text)
        path.chmod(0o755)
    env = dict(os.environ, HOME=str(tmp_path), PATH=f"{bin_dir}:{os.environ['PATH']}", CALLS=str(calls))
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
    _, calls = _sketch(tmp_path, shell_env, {"review-r2.md": "VERDICT: FIX\n", "review-r10.md": "VERDICT: PASS\n"})
    assert calls == "watcher\n"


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
    script = re.findall(r"```bash\n(.*?)```", _DOC.read_text(), re.S)[1]
    subprocess.run(
        ["bash", "-o", "pipefail", "-c", script, "merge-on-green.sh", "https://example.test/pull/1"],
        env=dict(env, CHECKS=checks, APPROVED=approved), capture_output=True, text=True,
    )
    assert calls.exists() == merged
