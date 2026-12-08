"""Core record types for the skill-composition experiments.

These are plain dataclasses on purpose. Every attempt is written to JSONL
and analysed later, possibly with other tools. A flat, explicit schema keeps
the logs easy to read, easy to diff and stable across harness versions.
"""

from __future__ import annotations

import dataclasses
import json
from dataclasses import dataclass, field
from typing import Any


@dataclass
class Task:
    """One exercise the agent must solve.

    `files` holds what the agent sees: the stub and the tests. `gold_files`
    holds the reference solution. The two are kept apart so the gold code
    can never leak into an agent's workspace. It is used only to check that
    the verifier itself works.
    """

    id: str
    source: str
    statement: str
    files: dict[str, str]
    test_path: str
    solution_path: str
    gold_files: dict[str, str]
    tokens_estimate: int
    invalid: bool = False
    # Appended after the existing defaulted fields so any positional
    # construction elsewhere in the codebase does not break.
    #
    # `lang` selects the verifier profile (see langs.py) used to run and
    # judge this task's tests; it defaults to "python" so every pre-existing
    # Task(...) call site keeps working unchanged.
    #
    # `expected_tests` is the anti-skip guard: the exact number of tests the
    # gold solution passed during selfcheck, pinned once and carried with the
    # task. A verifier that reports success while silently running fewer
    # tests than the gold — because a test got skipped, ignored, or filtered
    # out — must still be treated as a failure. Without this expected count,
    # a reduced-but-nonzero pass count looks identical to a real pass.
    lang: str = "python"
    expected_tests: int | None = None


@dataclass
class Skill:
    """One injectable skill document.

    `structure` records countable features (headings, code blocks, steps and
    so on). `kind` labels the document type. Both are recorded so effects can
    later be tied to document properties, not just to document identity.
    """

    id: str
    name: str
    description: str
    body: str
    text: str
    tokens: int
    structure: dict[str, int]
    kind: str


@dataclass
class Condition:
    """One experimental arm: the set of skills injected together.

    `factors` gives the boolean design matrix row, which supports factorial
    analysis. `injected_tokens` is kept so a skill's content effect can be
    separated from the effect of simply adding prompt length.
    """

    name: str
    skill_ids: tuple[str, ...]
    factors: dict[str, bool]
    injected_tokens: int
    # Which row of the control ladder this condition's ACTIVE factors inject.
    # Defaults to "real" so every pre-existing Condition(...) call site keeps
    # working. It exists so one run can hold a real-document cell and its
    # length-matched control cell together: a content-vs-control contrast must
    # be measured inside one run, because the no-document baseline was measured
    # to differ by 5-8 pp between separate runs (Study 1, RESULTS.md §7).
    layer: str = "real"


@dataclass
class Rollout:
    """One logged attempt: one task, under one condition, with one seed.

    This is the unit of statistical analysis. It holds everything needed to
    reproduce or audit the attempt, including the model, seed, cost, the
    reason it stopped, and a pointer to the full trajectory.
    """

    run_id: str
    task_id: str
    condition: str
    seed: int
    model: str
    success: bool
    turns: int
    prompt_tokens: int
    completion_tokens: int
    wallclock_s: float
    probes: dict = field(default_factory=dict)
    error: str | None = None
    trajectory_path: str = ""
    stopped_reason: str = ""
    # Appended after the existing defaulted fields so any positional
    # construction elsewhere in the codebase does not break.
    #
    # `injected_tokens` is the cost of the skill actually injected for this
    # rollout (analysis/stats.py::to_matrix reads it to build the
    # Pareto/token axis); `layer` records which row of the control ladder
    # ("real", "filler", "generic", "inverted", "shuffled") produced it.
    injected_tokens: int = 0
    layer: str = ""
    # Mechanical-failure and reproducibility record.
    #
    # `n_truncated` counts turns whose completion was cut off at
    # `max_completion_tokens`. That is a harness failure, not a wrong
    # answer, and it is counted per rollout (hence per condition) so a skill
    # that makes the model verbose is not silently penalised for mechanical
    # reasons. `verify_output` is the (truncated) verifier output, so a
    # failure can be audited without re-running it. `sampler` is the exact
    # sampler sent to the server, plus `enable_thinking` and the derived
    # per-cell seed.
    n_truncated: int = 0
    verify_output: str = ""
    sampler: dict = field(default_factory=dict)
    # Final-solution capture for the code-size follow-up.
    #
    # analysis/size.py measures the comment-stripped token count of the
    # agent's final solution against the gold solution, so the final source
    # has to be logged. `solution_files` maps a workspace-relative path to the
    # file's final content, read exactly as graded (byte-identical, including
    # line endings). Capture is bounded (per-file and file-count caps) so one
    # pathological run cannot bloat the results file; an over-cap file is
    # stored truncated and counted in `solution_truncated` rather than
    # silently cut, so the analysis can flag or exclude those rows.
    # Missing/unreadable files are simply absent from the dict.
    solution_files: dict[str, str] = field(default_factory=dict)
    solution_truncated: int = 0

    def to_json(self) -> str:
        """Serialise to one JSONL line. Key order is fixed so logs are diffable."""
        return json.dumps(dataclasses.asdict(self), ensure_ascii=False, sort_keys=True)

    @classmethod
    def from_json(cls, s: str) -> "Rollout":
        """Parse a JSONL line, ignoring unknown keys.

        Unknown keys are dropped so logs written by newer harness versions
        can still be loaded for pooled analysis.
        """
        data: dict[str, Any] = json.loads(s)
        known = {f.name for f in dataclasses.fields(cls)}
        return cls(**{k: v for k, v in data.items() if k in known})
