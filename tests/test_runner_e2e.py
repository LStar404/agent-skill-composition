"""End-to-end test of the whole pipeline with no model involved.

This builds a tiny synthetic polyglot-style task suite, points a real
config file at it, and drives skcompose.runner.main(...) with --dry-run
(MockLLM). It exists to protect the one property that matters most for a
multi-hour GPU run: that a crash or a corrupted results file never loses
completed work and never corrupts resume.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest
import yaml

from skcompose import runner

PROJECT_ROOT = Path(__file__).resolve().parents[1]
CORPUS_ROOT = PROJECT_ROOT / "data" / "corpus" / "pstack"

RESULT_KEYS = {"task_id", "condition", "seed", "success", "stopped_reason", "probes"}


def _write_exercise(practice_dir: Path, slug: str, double_or_triple: int) -> None:
    """Write one synthetic exercise: a stub that always fails, a test, and a gold example."""
    ex_dir = practice_dir / slug
    (ex_dir / ".docs").mkdir(parents=True, exist_ok=True)
    (ex_dir / ".meta").mkdir(parents=True, exist_ok=True)

    func = "double" if double_or_triple == 2 else "triple"

    stub_path = ex_dir / f"{slug}.py"
    stub_path.write_text(f"def {func}(x):\n    pass\n", encoding="utf-8")

    test_path = ex_dir / f"{slug}_test.py"
    test_path.write_text(
        f"from {slug} import {func}\n\n\n"
        f"def test_{func}():\n"
        f"    assert {func}(3) == {3 * double_or_triple}\n",
        encoding="utf-8",
    )

    (ex_dir / ".docs" / "instructions.md").write_text(
        f"Write a function `{func}(x)` that returns `x * {double_or_triple}`.\n",
        encoding="utf-8",
    )

    (ex_dir / ".meta" / "example.py").write_text(
        f"def {func}(x):\n    return x * {double_or_triple}\n", encoding="utf-8"
    )

    (ex_dir / ".meta" / "config.json").write_text(
        json.dumps(
            {
                "files": {
                    "solution": [f"{slug}.py"],
                    "test": [f"{slug}_test.py"],
                    "example": [".meta/example.py"],
                }
            }
        ),
        encoding="utf-8",
    )


def _build_suite(tmp_path: Path) -> Path:
    suite_root = tmp_path / "suite"
    practice_dir = suite_root / "python" / "exercises" / "practice"
    practice_dir.mkdir(parents=True, exist_ok=True)
    _write_exercise(practice_dir, "alpha", 2)
    _write_exercise(practice_dir, "beta", 3)
    return suite_root


def _build_design(tmp_path: Path) -> Path:
    design_path = tmp_path / "design.yaml"
    design_path.write_text(
        yaml.safe_dump(
            {
                "factors": [
                    {
                        "name": "prove",
                        "skill_id": "principle-prove-it-works",
                        "kind": "real",
                    },
                    {
                        "name": "root",
                        "skill_id": "principle-fix-root-causes",
                        "kind": "real",
                    },
                ]
            }
        ),
        encoding="utf-8",
    )
    return design_path


def _build_config(tmp_path: Path, tasks_root: Path, design_path: Path) -> Path:
    cfg_path = tmp_path / "config.yaml"
    cfg_path.write_text(
        yaml.safe_dump(
            {
                "corpus_root": str(CORPUS_ROOT),
                "design_path": str(design_path),
                "design_type": "factorial",
                "tasks_root": str(tasks_root),
                "lang": "python",
                "seeds": 1,
                "agent": {
                    "max_turns": 3,
                    "bash_timeout": 10,
                    "max_observation_chars": 2000,
                    "max_completion_tokens": 256,
                    "temperature": 0.0,
                    "token_cap": 20000,
                    "verify_timeout": 30,
                },
            }
        ),
        encoding="utf-8",
    )
    return cfg_path


def _read_valid_lines(path: Path) -> list[dict]:
    """Parse every line that is valid JSON, silently skipping malformed ones."""
    valid: list[dict] = []
    with open(path, "r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            try:
                valid.append(json.loads(line))
            except json.JSONDecodeError:
                continue
    return valid


@pytest.fixture(autouse=True)
def _skip_without_corpus():
    if not CORPUS_ROOT.is_dir():
        pytest.skip(f"real corpus not found at {CORPUS_ROOT}")


def test_runner_e2e_dry_run_resume_and_corruption_tolerance(tmp_path):
    tasks_root = _build_suite(tmp_path)
    design_path = _build_design(tmp_path)
    cfg_path = _build_config(tmp_path, tasks_root, design_path)
    run_dir = tmp_path / "run"

    argv = [
        "--config",
        str(cfg_path),
        "--run-dir",
        str(run_dir),
        "--run-id",
        "t0",
        "--dry-run",
        "--workers",
        "2",
    ]

    # --- first run: build the whole grid from scratch -----------------
    rc = runner.main(argv)
    assert rc == 0

    results_path = run_dir / "results.jsonl"
    assert results_path.is_file()

    lines = [l for l in results_path.read_text(encoding="utf-8").splitlines() if l.strip()]
    assert len(lines) == 8  # 2 tasks x 4 conditions (2^2 factors) x 1 seed

    records = []
    for line in lines:
        data = json.loads(line)
        assert RESULT_KEYS <= set(data.keys())
        records.append(data)

    # The mock model never fixes the stub and always submits on the first
    # turn: every rollout stops via "submit" and never succeeds.
    assert all(r["stopped_reason"] == "submit" for r in records)
    assert all(r["success"] is False for r in records)

    traj_dir = run_dir / "trajectories"
    assert traj_dir.is_dir()
    traj_files = [p for p in traj_dir.iterdir() if p.is_file()]
    assert len(traj_files) == 8

    # --- second run: resume must skip everything, not duplicate -------
    rc2 = runner.main(argv)
    assert rc2 == 0

    lines2 = [l for l in results_path.read_text(encoding="utf-8").splitlines() if l.strip()]
    assert len(lines2) == 8

    # --- third run: tolerate a truncated/corrupted last line ----------
    with open(results_path, "a", encoding="utf-8") as fh:
        fh.write('{"task_id": "alpha", "condition": "c00", "seed": 0, "succ\n')

    rc3 = runner.main(argv)
    assert rc3 == 0  # must not crash on the malformed line

    valid_records = _read_valid_lines(results_path)
    assert len(valid_records) == 8
