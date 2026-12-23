import json
from types import SimpleNamespace

import pytest

from experiments import c9_gate


@pytest.mark.parametrize("dirty,changed,exit_code,skipped,expected", [
    (False, False, 0, 0, "passed"), (True, False, 0, 0, "blocked"),
    (False, True, 0, 0, "blocked"), (False, False, 1, 0, "blocked"),
    (False, False, 0, 1, "blocked"),
])
def test_gate_never_releases_dirty_changed_failed_or_skipped_source(
        monkeypatch, tmp_path, dirty, changed, exit_code, skipped, expected):
    before = {"commit": "fixed", "source_dirty": dirty, "files": {"a.py": "one"}}
    after = {**before, "files": {"a.py": "two"}} if changed else before
    states = iter([before, after])
    monkeypatch.setattr(c9_gate, "source_state", lambda: next(states))

    def fake_run(command, **kwargs):
        report = c9_gate.Path(command[command.index("--junitxml")+1])
        report.write_text(f'<testsuites><testsuite tests="2" failures="{exit_code}" errors="0" skipped="{skipped}"/></testsuites>')
        return SimpleNamespace(returncode=exit_code)

    monkeypatch.setattr(c9_gate.subprocess, "run", fake_run)
    output = tmp_path / "report.json"
    status = c9_gate.run_gate(output)
    report = json.loads(output.read_text())
    assert report["status"] == expected
    assert status == (0 if expected == "passed" else 1)
    with pytest.raises(FileExistsError):
        c9_gate.run_gate(output)
