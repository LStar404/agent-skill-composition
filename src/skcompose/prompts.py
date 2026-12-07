"""Prompt construction and action parsing for the agent loop.

The prompt is deliberately plain, with no persona and no "you are an expert".
The study measures what injected skill documents add. Any extra framing in the
base prompt would interact with those documents and blur that measurement.

CRITICAL CONSTRAINT on ``SYSTEM_PREAMBLE``: it may state *facts about how
grading works*: what is graded, what submit does, that the provided stub does
not pass, and that the existing function names and signatures must be kept.
It must NEVER contain *strategy advice* such as "read the tests first", "run
pytest before submitting" or "plan before coding". Those are exactly the
behaviours the injected skills prescribe. Every condition, including the
no-skill control, shares this preamble byte-for-byte, so any strategy text
here would be applied to the control arm too and would absorb the treatment
effect being measured. Strategy lives only in skills.
"""

from __future__ import annotations

import re
from typing import Any

SYSTEM_PREAMBLE: str = (
    "You solve a programming exercise in the current directory. "
    "The exercise's tests are the acceptance criterion: the task is done when they pass.\n"
    "\n"
    "Protocol:\n"
    "- Reply with exactly ONE action per turn, inside <action> and </action>.\n"
    "- The payload of <action> is one or more bash commands. They run in the task "
    "directory, and you will see their output.\n"
    "- Everything outside the tags is your own notes and is kept in the conversation.\n"
    "- You may run the tests at any time.\n"
    "- Do NOT modify the test file. Grading restores the original tests, so editing "
    "them will not help you.\n"
    "- To finish, reply with exactly <action>submit</action>.\n"
    "\n"
    "Grading:\n"
    "Only the files on disk are graded. <action>submit</action> ends the episode "
    "immediately and runs the tests against the workspace exactly as it is at that "
    "moment: code written in your message outside an <action> block is never saved "
    "and never executed. The provided stub does not pass the tests. The tests import "
    "the existing function names from the solution file, so keep those names and "
    "their signatures. Submitting without changing the workspace can only score zero."
)

_ACTION_RE = re.compile(r"<action>(.*?)</action>", re.IGNORECASE | re.DOTALL)


def build_system_prompt(skill_block: str) -> str:
    """Return the system prompt for one condition.

    With an empty block, the result is byte-identical to the no-skill control.
    Every condition must differ from the others in the skill block and nothing
    else. Even a stray separator would add a second difference and confound
    the comparison.
    """
    if not skill_block:
        return SYSTEM_PREAMBLE
    return SYSTEM_PREAMBLE + "\n\n" + skill_block


def build_user_prompt(task: Any, listing: list[str]) -> str:
    """Return the first user message: the statement, the files and how to test.

    Naming the test command and the solution file up front means turns are not
    spent rediscovering the layout. That cuts variance unrelated to the
    skills under study.
    """
    files = "\n".join(f"- {p}" for p in listing) if listing else "- (empty)"
    return (
        f"{task.statement.strip()}\n"
        f"\n"
        f"Files in the workspace:\n"
        f"{files}\n"
        f"\n"
        f"Run the tests with `python -m pytest {task.test_path}`; "
        f"write your solution in `{task.solution_path}`."
    )


def parse_action(text: str) -> tuple[str | None, str | None]:
    """Extract the action from a model reply.

    Only the LAST ``<action>`` block counts. Models often quote or draft an
    action in their notes before committing to the real one. Tags match
    case-insensitively. Returns ``('submit', None)``, ``('bash', payload)``,
    or ``(None, None)`` when there is no block or the block is empty.
    """
    matches = _ACTION_RE.findall(text or "")
    if not matches:
        return None, None
    payload = matches[-1].strip()
    if not payload:
        return None, None
    if payload.lower() == "submit":
        return "submit", None
    return "bash", payload
