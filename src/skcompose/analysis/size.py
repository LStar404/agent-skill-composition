"""Code-size follow-up: two co-primary outcomes on tasks the model already solves.

WHY
---
The main study measured pass rate on short verifiable tasks, and most of them
could not respond to the treatment. The skill library claims something else:
"less code, same behaviour". This module tests that claim on tasks screened to
at least 80 % baseline pass, using two co-primary outcomes:

1. NON-INFERIORITY ON PASS RATE (one-sided). H0: diff <= -margin against
   H1: diff > -margin, in success-probability units (0.05 = 5 pp).
2. SUPERIORITY ON CODE SIZE (two-sided) on the log of
   ``code_size(agent) / code_size(gold)``, reported as a geometric-mean ratio.

UNIT OF INFERENCE = TASK
------------------------
Seeds are averaged inside each (task, condition) cell and are never treated as
independent observations. Each task gives one within-task contrast; tasks are
weighted equally; CIs use Student t with n_tasks - 1 df.

FAILED RUNS
-----------
A failed run has no solution, so it cannot enter the primary size analysis,
which uses successful runs only. That exclusion is never silent: failed-run
counts are reported, the primary estimate is refused when a condition has no
successful run to measure, and the ``failures_as_infinite`` variant brings
failures back by IMPUTATION at ``max(observed ratios) * 2``. That ceiling is
ARBITRARY and is reported only as a sensitivity check, never as the primary.

REFUSALS
--------
The estimators return ``None`` plus a note, rather than a number the data cannot
support, when the baseline or treatment condition is absent or ambiguous, a task
lacks either condition, keys are duplicated, an outcome is non-numeric, a task
loses all rows to error filtering, or fewer than 3 tasks contribute a contrast.
Errored rollouts are excluded and their count is reported.
"""

from __future__ import annotations

import math
import numbers
import os
import re
from collections import Counter, defaultdict
from typing import Any, Callable, Mapping, Sequence

import numpy as np
from scipy import stats

BASELINE = "c0000"
MIN_TASKS = 3
ALPHA = 0.05
NONINF_MARGIN = 0.05
CEILING_FACTOR = 2.0
PP = 100.0

IMPUTATION_RULE = (
    "each failed run is assigned the size ratio max(observed ratios) * 2, where the max is over "
    "every successful, measured run of both conditions and all tasks; the factor 2 is ARBITRARY "
    "and this variant is a SENSITIVITY CHECK only, never the primary analysis")
JOINT_DEFINITION = (
    "per task, rank the two conditions on pass rate (higher is better) and on mean log size ratio "
    "(smaller is better), rank 1 = better, ties 1.5; composite = (rank_T - rank_B)_pass + "
    "(rank_T - rank_B)_size = -sign(pass diff) + sign(log size diff), in [-2, 2]; "
    "negative favours the treatment; mean over tasks with a t(n-1) interval (exploratory)")
SCOPE_LINE = (
    "Scope: this tests whether the treatment keeps pass rate within the margin while producing "
    "fewer tokens after comments and whitespace are removed. It is NOT a test of code quality, "
    "readability or maintainability; size is a proxy measured with an approximate normaliser.")

_LANG_ALIASES = {"python": "python", "py": "python", "go": "go", "golang": "go",
                 "rust": "rust", "rs": "rust"}
_PY_DOC_PREFIX = re.compile(r"[ \t]*([rRuUbBfF]{0,2})")
_RUST_RAW = re.compile(r'b?r(#*)"')
_CHAR_LIT = re.compile(
    r"'(?:\\(?:x[0-9a-fA-F]{2}|u\{[0-9a-fA-F]{1,6}\}|u[0-9a-fA-F]{4}|U[0-9a-fA-F]{8}|[0-7]{3}|.)"
    r"|[^\\'\n])'")


def _canon_lang(lang: str) -> str:
    key = str(lang).lower()
    if key not in _LANG_ALIASES:
        raise ValueError(f"unsupported lang {lang!r}; expected one of {sorted(_LANG_ALIASES)}")
    return _LANG_ALIASES[key]


def _py_string_end(text: str, j: int, delim: str) -> int:
    n = len(text)
    single = len(delim) == 1
    while j < n:
        c = text[j]
        if c == "\\":
            j += 2
            continue
        if single and c == "\n":
            return j
        if text.startswith(delim, j):
            return j + len(delim)
        j += 1
    return n


def _strip_python(text: str) -> str:
    out: list[str] = []
    i, n, depth = 0, len(text), 0
    while i < n:
        ch = text[i]
        if ch == "#":
            j = text.find("\n", i)
            i = n if j < 0 else j
            continue
        if ch in "\"'":
            triple = text.startswith(ch * 3, i)
            delim = ch * 3 if triple else ch
            end = _py_string_end(text, i + len(delim), delim)
            if triple and depth == 0:
                buf = "".join(out)
                line = buf[buf.rfind("\n") + 1:]
                m = _PY_DOC_PREFIX.fullmatch(line)
                nl = text.find("\n", end)
                rest = text[end: n if nl < 0 else nl].strip()
                if m and (not rest or rest.startswith("#")):
                    prefix = m.group(1)
                    out = [buf[:len(buf) - len(prefix)] if prefix else buf]
                    i = end
                    continue
            out.append(text[i:end])
            i = end
            continue
        if ch in "([{":
            depth += 1
        elif ch in ")]}":
            depth = max(0, depth - 1)
        out.append(ch)
        i += 1
    return "".join(out)


def _quoted_end(text: str, j: int, q: str) -> int:
    n = len(text)
    while j < n:
        c = text[j]
        if c == "\\":
            j += 2
            continue
        if c == q:
            return j + 1
        j += 1
    return n


def _block_end(text: str, i: int, nested: bool) -> int:
    n, depth, j = len(text), 1, i + 2
    while j < n:
        if nested and text.startswith("/*", j):
            depth += 1
            j += 2
        elif text.startswith("*/", j):
            depth -= 1
            j += 2
            if depth == 0:
                return j
        else:
            j += 1
    return n


def _is_ident(c: str) -> bool:
    return c.isalnum() or c == "_"


def _strip_c_like(text: str, lang: str) -> str:
    out: list[str] = []
    i, n = 0, len(text)
    while i < n:
        ch = text[i]
        if text.startswith("//", i):
            j = text.find("\n", i)
            i = n if j < 0 else j
            continue
        if text.startswith("/*", i):
            i = _block_end(text, i, nested=(lang == "rust"))
            out.append(" ")
            continue
        if ch == '"':
            end = _quoted_end(text, i + 1, '"')
            out.append(text[i:end])
            i = end
            continue
        if ch == "`" and lang == "go":
            j = text.find("`", i + 1)
            end = n if j < 0 else j + 1
            out.append(text[i:end])
            i = end
            continue
        if lang == "rust" and ch in "rb" and (i == 0 or not _is_ident(text[i - 1])):
            m = _RUST_RAW.match(text, i)
            if m:
                close = '"' + m.group(1)
                j = text.find(close, m.end())
                end = n if j < 0 else j + len(close)
                out.append(text[i:end])
                i = end
                continue
        if ch == "'":
            m = _CHAR_LIT.match(text, i)
            if m:
                out.append(m.group(0))
                i = m.end()
                continue
            out.append(ch)
            i += 1
            continue
        out.append(ch)
        i += 1
    return "".join(out)


def normalise_source(text: str, lang: str = "python") -> str:
    """Approximate formatter output: comments and whitespace removed.

    THIS IS A PROXY. A real formatter (``black``, ``gofmt``, ``rustfmt``) would
    be better, but one may not be installed, so this function only:

    * python: removes ``#`` comments and docstring-style triple-quoted strings
      (a triple-quoted literal standing alone as a statement at bracket depth 0,
      with an optional r/u/b/f prefix);
    * go / rust: removes ``//`` line comments and ``/* */`` block comments
      (nested for rust); a block comment becomes one space so tokens do not merge;
    * keeps string, raw-string and char/rune literals intact, so a comment marker
      inside quotes is never treated as a comment;
    * drops blank lines, rstrips every line, removes the leading whitespace that
      every non-blank line shares (a common dedent), and joins with newlines.

    The metric is therefore "comments and whitespace removed", which is what the
    claim being tested is about. Known approximations: blank lines inside a
    multi-line string literal are also dropped, and tabs are not expanded. Neither
    changes the default whitespace-split token count.
    """
    canon = _canon_lang(lang)
    src = str(text).replace("\r\n", "\n").replace("\r", "\n")
    stripped = _strip_python(src) if canon == "python" else _strip_c_like(src, canon)
    lines = [ln.rstrip() for ln in stripped.split("\n")]
    lines = [ln for ln in lines if ln.strip()]
    if not lines:
        return ""
    indents = [ln[:len(ln) - len(ln.lstrip())] for ln in lines]
    common = os.path.commonprefix(indents)
    return "\n".join(ln[len(common):] for ln in lines)


def code_size(text: str, lang: str = "python",
              tokenizer: Callable[[str], Any] | None = None) -> int:
    """Token count of ``normalise_source(text, lang)``.

    Default: ``len(normalised.split())``. An injected ``tokenizer`` gets the
    normalised text and may return either an int count or a sized sequence.
    """
    norm = normalise_source(text, lang)
    if tokenizer is None:
        return len(norm.split())
    out = tokenizer(norm)
    if isinstance(out, bool):
        raise TypeError("tokenizer returned a bool; expected a count or a sequence of tokens")
    if isinstance(out, numbers.Integral):
        return int(out)
    return len(out)


def size_ratio(agent_source: str, gold_source: str, lang: str = "python",
               tokenizer: Callable[[str], Any] | None = None) -> float | None:
    """``code_size(agent) / code_size(gold)``; ``None`` when the gold size is 0."""
    g = code_size(gold_source, lang, tokenizer)
    if g <= 0:
        return None
    return code_size(agent_source, lang, tokenizer) / g


def _as_outcome(v: Any) -> float | None:
    if isinstance(v, bool):
        return float(v)
    if isinstance(v, numbers.Real):
        f = float(v)
        return f if math.isfinite(f) else None
    return None


def _join_files(files: Mapping[str, Any]) -> str | None:
    parts = [str(files[k]) for k in sorted(files, key=str) if files[k] is not None]
    return "\n".join(parts) if parts else None


def _solution_text(r: Mapping[str, Any]) -> str | None:
    files = r.get("solution_files")
    if isinstance(files, Mapping):
        return _join_files(files)
    src = r.get("solution_source")
    return src if isinstance(src, str) else None


def _gold_text(g: Any) -> str | None:
    if isinstance(g, str):
        return g
    if isinstance(g, Mapping):
        return _join_files(g)
    return None


def _tsum(values: Sequence[float]) -> dict:
    d = np.asarray(values, dtype=float)
    n = int(d.size)
    est = float(d.mean())
    sd = float(d.std(ddof=1)) if n > 1 else 0.0
    se = sd / math.sqrt(n)
    df = n - 1
    q90 = float(stats.t.ppf(0.95, df))
    q95 = float(stats.t.ppf(0.975, df))
    return {"est": est, "se": se, "df": df,
            "ci90": [est - q90 * se, est + q90 * se],
            "ci95": [est - q95 * se, est + q95 * se]}


def _sign(x: float) -> int:
    if abs(x) < 1e-12:
        return 0
    return 1 if x > 0 else -1


def _empty_pass(margin: float) -> dict:
    return {"est": None, "se": None, "ci90": None, "ci95": None, "df": None,
            "t": None, "t_superiority": None, "p_superiority": None, "p_noninf": None,
            "noninferior": None, "margin": margin, "alpha": ALPHA,
            "test_noninf": "ONE-SIDED t (non-inferiority): H0 diff <= -margin vs H1 diff > -margin; "
                           "'t' and 'p_noninf' refer to this test",
            "test_superiority": "one-sided t (pass-rate superiority, secondary): H0 diff <= 0",
            "units": "success probability (0.05 = 5 pp); diff = treatment - baseline",
            "n_tasks": 0, "per_task": {}, "notes": []}


def _empty_size() -> dict:
    return {"log_ratio_est": None, "ratio_est_geometric": None, "se": None,
            "ci90": None, "ci95": None, "log_ci90": None, "log_ci95": None,
            "df": None, "t": None, "p": None, "superior": None, "alpha": ALPHA,
            "test": "TWO-SIDED t (superiority on size): H0 mean within-task difference of mean "
                    "log size ratio (treatment - baseline) = 0",
            "units": "se and log_ci* on the log scale; ci90/ci95 and ratio_est_geometric on the "
                     "ratio scale (treatment size / baseline size, each relative to gold)",
            "n_tasks_with_both": 0, "per_task": {}, "notes": []}


def _empty_fai() -> dict:
    d = _empty_size()
    d.update(sensitivity_only=True, primary=False, imputation_rule=IMPUTATION_RULE,
             ceiling_ratio=None, n_imputed={})
    return d


def _empty_joint() -> dict:
    return {"est": None, "se": None, "ci90": None, "ci95": None, "df": None, "t": None, "p": None,
            "n_tasks": 0, "per_task": {}, "exploratory": True, "definition": JOINT_DEFINITION,
            "notes": []}


def _finish(res: dict) -> dict:
    for name in ("pass", "size", "failures_as_infinite", "joint"):
        for n in res[name]["notes"]:
            res["notes"].append(f"[{name}] {n}")
    return res


def _refuse(res: dict, msg: str) -> dict:
    res["notes"].append(f"refusing: {msg}")
    return _finish(res)


def _fill_size(out: dict, per_task: dict[str, float]) -> None:
    s = _tsum(list(per_task.values()))
    est, se, df = s["est"], s["se"], s["df"]
    if se > 0:
        t = est / se
        p = float(min(1.0, 2.0 * stats.t.sf(abs(t), df)))
    else:
        t = None
        p = 0.0 if _sign(est) != 0 else 1.0
        out["notes"].append("all within-task differences identical (se = 0); p-value is degenerate")
    out.update(log_ratio_est=est, ratio_est_geometric=math.exp(est), se=se, df=df, t=t, p=p,
               log_ci90=s["ci90"], log_ci95=s["ci95"],
               ci90=[math.exp(x) for x in s["ci90"]], ci95=[math.exp(x) for x in s["ci95"]],
               superior=bool(p < ALPHA and est < 0), n_tasks_with_both=len(per_task),
               per_task=dict(per_task))


def co_primary(rows: Sequence[Mapping[str, Any]], gold_sources: Mapping[str, Any],
               margin: float = NONINF_MARGIN, lang: str = "python",
               tokenizer: Callable[[str], Any] | None = None, *,
               baseline: str = BASELINE, treatment: str | None = None) -> dict:
    """Co-primary analysis: pass-rate non-inferiority plus code-size superiority.

    ``rows`` are rollout dicts with ``task_id``, ``condition``, ``seed`` and
    ``success``, plus ``solution_files`` (file -> final content, joined in sorted
    path order) or ``solution_source``. ``gold_sources`` maps task_id to the gold
    source, as a str or a file -> content mapping.

    The comparison is ``treatment`` against ``baseline`` (default ``c0000``). If
    ``treatment`` is None there must be exactly one other condition, otherwise the
    call is refused rather than guessed.
    """
    _canon_lang(lang)
    if not (isinstance(margin, numbers.Real) and not isinstance(margin, bool)
            and math.isfinite(float(margin)) and float(margin) > 0):
        raise ValueError(f"margin must be a positive finite number, got {margin!r}")
    margin = float(margin)
    res: dict[str, Any] = {"n_tasks": 0, "margin": margin, "baseline": baseline,
                           "treatment": treatment, "lang": lang,
                           "pass": _empty_pass(margin), "size": _empty_size(),
                           "failures_as_infinite": _empty_fai(), "joint": _empty_joint(),
                           "notes": []}
    rows = list(rows)
    kept = [r for r in rows if not r.get("error")]
    n_err = len(rows) - len(kept)
    if n_err:
        res["notes"].append(f"{n_err} errored rollout(s) excluded as infrastructure failures")

    conds = sorted({str(r.get("condition", "")) for r in kept})
    if baseline not in conds:
        return _refuse(res, f"baseline condition {baseline!r} absent (conditions present: {conds})")
    if treatment is None:
        others = [c for c in conds if c != baseline]
        if not others:
            return _refuse(res, "treatment condition missing: only the baseline is present")
        if len(others) > 1:
            return _refuse(res, f"{len(others)} non-baseline conditions {others}; "
                                "pass treatment= explicitly rather than let the code guess")
        treatment = others[0]
    elif treatment not in conds:
        return _refuse(res, f"treatment condition {treatment!r} missing (present: {conds})")
    if treatment == baseline:
        return _refuse(res, "treatment equals baseline")
    res["treatment"] = treatment
    B, T = baseline, treatment
    ignored = [c for c in conds if c not in (B, T)]
    if ignored:
        res["notes"].append(f"condition(s) {ignored} ignored (not part of this contrast)")

    pair_all = [r for r in rows if str(r.get("condition", "")) in (B, T)]
    use = [r for r in kept if str(r.get("condition", "")) in (B, T)]
    counts = Counter((str(r.get("task_id")), str(r.get("condition")), str(r.get("seed")))
                     for r in use)
    dups = sorted(k for k, v in counts.items() if v > 1)
    if dups:
        return _refuse(res, f"{len(dups)} duplicate (task_id, condition, seed) key(s), "
                            f"e.g. {dups[:3]}")

    by: dict[str, dict[str, list[tuple[str, float, Mapping]]]] = defaultdict(
        lambda: {B: [], T: []})
    bad = 0
    for r in use:
        y = _as_outcome(r.get("success"))
        if y is None:
            bad += 1
            continue
        by[str(r.get("task_id"))][str(r.get("condition"))].append((str(r.get("seed")), y, r))
    if bad:
        return _refuse(res, f"{bad} row(s) with missing or non-numeric 'success'")
    lost = sorted({str(r.get("task_id")) for r in pair_all} - set(by))
    if lost:
        return _refuse(res, f"task(s) with no usable rows after error filtering: {lost} "
                            "(would silently shrink the task set)")
    tasks = sorted(by)
    incomplete = [t for t in tasks if not by[t][B] or not by[t][T]]
    if incomplete:
        return _refuse(res, f"a condition is missing for task(s) {incomplete}; every task must "
                            "contribute both conditions")
    if len(tasks) < MIN_TASKS:
        return _refuse(res, f"only {len(tasks)} task(s) contribute a within-task contrast "
                            f"(< {MIN_TASKS}); a task-level t interval is unsupported")
    for t in tasks:
        for c in (B, T):
            by[t][c].sort(key=lambda x: x[0])
    seed_n = [len(by[t][c]) for t in tasks for c in (B, T)]
    if min(seed_n) != max(seed_n):
        res["notes"].append(f"unequal seeds per cell (min {min(seed_n)}, max {max(seed_n)}); "
                            "cell means used, tasks equally weighted")
    res["n_tasks"] = len(tasks)

    P = res["pass"]
    per_pass: dict[str, dict] = {}
    for t in tasks:
        pb = float(np.mean([y for _, y, _ in by[t][B]]))
        pt = float(np.mean([y for _, y, _ in by[t][T]]))
        per_pass[t] = {"baseline": pb, "treatment": pt, "diff": pt - pb,
                       "n_baseline": len(by[t][B]), "n_treatment": len(by[t][T])}
    s = _tsum([per_pass[t]["diff"] for t in tasks])
    est, se, df = s["est"], s["se"], s["df"]
    if se > 0:
        t_ni = (est + margin) / se
        t_sup = est / se
        p_ni = float(stats.t.sf(t_ni, df))
        p_sup = float(stats.t.sf(t_sup, df))
    else:
        t_ni = t_sup = None
        p_ni = 0.0 if est > -margin else 1.0
        p_sup = 0.0 if est > 0 else 1.0
        P["notes"].append("all within-task pass differences identical (se = 0); "
                          "p-values are degenerate")
    P.update(est=est, se=se, df=df, ci90=s["ci90"], ci95=s["ci95"], t=t_ni,
             t_superiority=t_sup, p_noninf=p_ni, p_superiority=p_sup,
             noninferior=bool(p_ni < ALPHA), n_tasks=len(tasks), per_task=per_pass)

    S, F = res["size"], res["failures_as_infinite"]
    gold_size: dict[str, int] = {}
    no_gold, zero_gold = [], []
    for t in tasks:
        g = _gold_text(gold_sources.get(t)) if gold_sources is not None else None
        if g is None:
            no_gold.append(t)
            continue
        gs = code_size(g, lang, tokenizer)
        if gs <= 0:
            zero_gold.append(t)
            continue
        gold_size[t] = gs
    for msg, lst in (("no gold source", no_gold), ("zero-size gold source", zero_gold)):
        if lst:
            for d in (S, F):
                d["notes"].append(f"task(s) with {msg} excluded from size analyses: {lst}")

    logs: dict[str, dict[str, list[float]]] = {t: {B: [], T: []} for t in gold_size}
    ratios: list[float] = []
    fails: dict[str, dict[str, int]] = {t: {B: 0, T: 0} for t in gold_size}
    unmeasured: Counter = Counter()
    zero_agent: Counter = Counter()
    for t in sorted(gold_size):
        for c in (B, T):
            for _, y, r in by[t][c]:
                if y >= 1.0:
                    txt = _solution_text(r)
                    if txt is None:
                        unmeasured[c] += 1
                        continue
                    sz = code_size(txt, lang, tokenizer)
                    if sz <= 0:
                        zero_agent[c] += 1
                        continue
                    ratio = sz / gold_size[t]
                    ratios.append(ratio)
                    logs[t][c].append(math.log(ratio))
                else:
                    fails[t][c] += 1
    n_fail = {c: sum(fails[t][c] for t in fails) for c in (B, T)}
    n_succ = {c: sum(len(logs[t][c]) for t in logs) for c in (B, T)}
    S["notes"].append(f"failed runs excluded from the primary size analysis (no solution): "
                      f"{B}={n_fail[B]}, {T}={n_fail[T]}; see failures_as_infinite")
    for c in (B, T):
        if unmeasured[c]:
            for d in (S, F):
                d["notes"].append(f"{unmeasured[c]} successful {c} run(s) without a recorded "
                                  "solution excluded (logging defect)")
        if zero_agent[c]:
            for d in (S, F):
                d["notes"].append(f"{zero_agent[c]} successful {c} run(s) with a zero-size "
                                  "solution excluded")

    both = [t for t in sorted(logs) if logs[t][B] and logs[t][T]]
    excluded = [t for t in sorted(logs) if t not in both]
    if excluded:
        S["notes"].append(f"task(s) without a successful measured run in both conditions: {excluded}")
    for c in (B, T):
        if n_succ[c] == 0:
            S["notes"].append(f"no successful {c} run to measure: the primary size analysis is "
                              "undefined (failures_as_infinite is a sensitivity check only)")
    per_size = {t: float(np.mean(logs[t][T]) - np.mean(logs[t][B])) for t in both}
    S["n_tasks_with_both"] = len(both)
    if len(both) < MIN_TASKS:
        S["notes"].append(f"refusing: only {len(both)} task(s) with a size contrast (< {MIN_TASKS})")
    else:
        _fill_size(S, per_size)

    F["n_imputed"] = {B: n_fail[B], T: n_fail[T]}
    if not ratios:
        F["notes"].append("refusing: no observed ratio, so the imputation ceiling is undefined")
    else:
        ceiling = max(ratios) * CEILING_FACTOR
        F["ceiling_ratio"] = ceiling
        lc = math.log(ceiling)
        vals = {t: {c: logs[t][c] + [lc] * fails[t][c] for c in (B, T)} for t in sorted(logs)}
        fboth = [t for t in sorted(vals) if vals[t][B] and vals[t][T]]
        per_f = {t: float(np.mean(vals[t][T]) - np.mean(vals[t][B])) for t in fboth}
        F["n_tasks_with_both"] = len(fboth)
        F["notes"].append(f"SENSITIVITY ONLY: {IMPUTATION_RULE} (ceiling = {ceiling:.6g})")
        if len(fboth) < MIN_TASKS:
            F["notes"].append(f"refusing: only {len(fboth)} task(s) with a contrast (< {MIN_TASKS})")
        else:
            _fill_size(F, per_f)

    J = res["joint"]
    jt = [t for t in tasks if t in per_size]
    if len(jt) < MIN_TASKS or S["log_ratio_est"] is None:
        J["notes"].append(f"refusing: only {len(jt)} task(s) have both a pass and a size contrast "
                          f"(< {MIN_TASKS}) or the primary size analysis was refused")
    else:
        comp = {t: float(-_sign(per_pass[t]["diff"]) + _sign(per_size[t])) for t in jt}
        js = _tsum(list(comp.values()))
        if js["se"] > 0:
            jtv = js["est"] / js["se"]
            jp = float(min(1.0, 2.0 * stats.t.sf(abs(jtv), js["df"])))
        else:
            jtv = None
            jp = 0.0 if _sign(js["est"]) != 0 else 1.0
        J.update(est=js["est"], se=js["se"], ci90=js["ci90"], ci95=js["ci95"], df=js["df"],
                 t=jtv, p=jp, n_tasks=len(jt), per_task=comp)
    return _finish(res)


def _pp(x: float | None) -> str:
    return "NA" if x is None else f"{x * PP:+.2f} pp"


def _pci(ci: Sequence[float] | None) -> str:
    return "NA" if not ci else f"[{ci[0] * PP:+.2f}, {ci[1] * PP:+.2f}]"


def _rci(ci: Sequence[float] | None) -> str:
    return "NA" if not ci else f"[{ci[0]:.3f}, {ci[1]:.3f}]"


def _p(x: float | None) -> str:
    return "NA" if x is None else f"{x:.4f}"


def _size_row(label: str, d: dict) -> str:
    if d.get("log_ratio_est") is None:
        verdict = "NOT ESTIMATED"
        est = "NA"
    else:
        est = f"{d['ratio_est_geometric']:.3f}x"
        if d["p"] is not None and d["p"] < ALPHA:
            verdict = "SMALLER (superior)" if d["log_ratio_est"] < 0 else "LARGER"
        else:
            verdict = "no significant difference"
    return (f"{label:<36s} {est:>12s}  {_rci(d.get('ci90')):<20s} {_rci(d.get('ci95')):<20s} "
            f"{_p(d.get('p')):>8s}  {verdict}")


def format_report(res: dict) -> str:
    """Compact text table of the co-primary result for RESULTS.md."""
    P, S = res.get("pass") or {}, res.get("size") or {}
    F, J = res.get("failures_as_infinite") or {}, res.get("joint") or {}
    m = res.get("margin", NONINF_MARGIN)
    L = ["CODE-SIZE FOLLOW-UP -- CO-PRIMARY OUTCOMES (task-level; seeds averaged within task)",
         f"{res.get('treatment')} vs baseline {res.get('baseline')}; tasks with a pass contrast: "
         f"{res.get('n_tasks')}; tasks with both sizes: {S.get('n_tasks_with_both', 0)}; "
         f"sensitivity tasks: {F.get('n_tasks_with_both', 0)}",
         "",
         f"{'outcome':<36s} {'estimate':>12s}  {'90% CI':<20s} {'95% CI':<20s} {'p':>8s}  verdict"]
    if P.get("est") is None:
        pv = "NOT ESTIMATED"
    else:
        pv = (f"NON-INFERIOR (margin -{m * PP:.2f} pp)" if P.get("noninferior")
              else f"NOT NON-INFERIOR (margin -{m * PP:.2f} pp)")
    L.append(f"{'pass diff, one-sided non-inferiority':<36s} {_pp(P.get('est')):>12s}  "
             f"{_pci(P.get('ci90')):<20s} {_pci(P.get('ci95')):<20s} "
             f"{_p(P.get('p_noninf')):>8s}  {pv}")
    L.append(_size_row("size ratio (geo), two-sided", S))
    L.append(_size_row("SENSITIVITY failures imputed", F))
    if J.get("est") is None:
        L.append(f"{'joint rank diff (exploratory)':<36s} {'NA':>12s}  {'NA':<20s} {'NA':<20s} "
                 f"{'NA':>8s}  NOT ESTIMATED")
    else:
        L.append(f"{'joint rank diff (exploratory)':<36s} {J['est']:>+12.3f}  "
                 f"{_rci(J.get('ci90')):<20s} {_rci(J.get('ci95')):<20s} {_p(J.get('p')):>8s}  "
                 "negative favours treatment")
    if F.get("ceiling_ratio") is not None:
        L.append(f"  sensitivity ceiling ratio = {F['ceiling_ratio']:.4g} (max observed x "
                 f"{CEILING_FACTOR:g}; arbitrary; never primary)")
    L.append("")
    L.append(SCOPE_LINE)
    notes = res.get("notes") or []
    if notes:
        L.append("")
        L.append("Notes:")
        L.extend(f"  - {n}" for n in notes)
    return "\n".join(L)
