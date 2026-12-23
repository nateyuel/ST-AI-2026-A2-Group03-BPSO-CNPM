"""Run the full local suite and record a C9 gate for this exact source state.

Run again after any merge. A passing report is CPU regression evidence, not a
CUDA benchmark or evidence that unmerged teammates' code has passed.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import xml.etree.ElementTree as ET

from experiments.c9_regression import REFERENCE, ROOT


def source_state():
    paths = []
    for directory in ("cnpm", "experiments", "analysis", "configs", "tests"):
        paths.extend(p for p in (ROOT / directory).rglob("*")
                     if p.is_file() and p.suffix in (".py", ".yaml", ".yml", ".json"))
    paths.append(ROOT / "requirements.txt")
    hashes = {str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(paths)}
    commit = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()
    dirty = subprocess.check_output(["git", "status", "--porcelain", "--", "cnpm", "experiments",
                                    "analysis", "configs", "tests", "requirements.txt"], cwd=ROOT, text=True)
    return {"commit": commit, "source_dirty": bool(dirty.strip()), "files": hashes}


def run_gate(output, threads=2):
    import torch
    output = Path(output)
    if output.exists():
        raise FileExistsError(f"Refusing to overwrite {output}")
    if threads < 1:
        raise ValueError("threads must be positive")
    before = source_state()
    env = {**os.environ, "OMP_NUM_THREADS": str(threads), "MKL_NUM_THREADS": str(threads),
           "MPLBACKEND": "Agg"}
    with tempfile.TemporaryDirectory(prefix="bpso-c9-gate-") as directory:
        junit = Path(directory) / "pytest.xml"
        command = [sys.executable, "-m", "pytest", "-q", "--junitxml", str(junit)]
        result = subprocess.run(command, cwd=ROOT, env=env)
        suites = ET.parse(junit).getroot().iter("testsuite") if junit.exists() else []
        counts = {k: 0 for k in ("tests", "failures", "errors", "skipped")}
        for suite in suites:
            for key in counts:
                counts[key] += int(suite.get(key, 0))
    after = source_state()
    unchanged = before == after
    passed = (result.returncode == 0 and counts["tests"] > 0 and
              not any(counts[k] for k in ("failures", "errors", "skipped")) and
              unchanged and not before["source_dirty"])
    report = {"status": "passed" if passed else "blocked", "reference_commit": REFERENCE,
              "checked_at_utc": datetime.now(timezone.utc).isoformat(),
              "python": sys.version, "torch": torch.__version__, "device": "cpu",
              "pytest_exit_code": result.returncode, "pytest_counts": counts,
              "source_unchanged_during_tests": unchanged, "source": before,
              "scope": "All code present at this commit; rerun after integration changes."}
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    print(f"C9 {report['status']}: {output}")
    return 0 if passed else 1


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--threads", type=int, default=2)
    args = parser.parse_args()
    raise SystemExit(run_gate(args.output, args.threads))
