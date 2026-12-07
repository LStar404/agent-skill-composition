"""skcompose: a harness for measuring how injected "skill" documents affect
an LLM agent's ability to fix Python exercises.

Only the code version is exported here. Every logged rollout can then be
tagged with the exact code that produced it, so results from different
harness revisions are never pooled by accident.
"""

from .version import VERSION

__all__ = ["VERSION"]
