"""Tests for the code-size follow-up analysis."""

import math

import pytest

from skcompose.analysis.size import (
    co_primary,
    code_size,
    format_report,
    normalise_source,
    size_ratio,
)

BASE = "c0000"
TREAT = "c0001"
GOLD = " ".join(f"g{i}" for i in range(20))  # 20 tokens


def _sol(n):
    return " ".join(f"a{i}" for i in range(n))


def make_rows(n_tasks=8, seeds=10, base_fail=lambda t: 0, treat_fail=lambda t: 0,
              treat_tokens=lambda t: 20, base_tokens=20):
    rows = []
    for ti in range(n_tasks):
        tid = f"t{ti:02d}"
        for cond, nfail, ntok in ((BASE, base_fail(ti), base_tokens),
                                  (TREAT, treat_fail(ti), treat_tokens(ti))):
            for s in range(seeds):
                ok = s >= nfail
                r = {"task_id": tid, "condition": cond, "seed": s, "success": ok}
                if ok:
                    r["solution_files"] = {"solution.py": _sol(ntok)}
                else:
                    r["solution_source"] = None
                rows.append(r)
    gold = {f"t{ti:02d}": GOLD for ti in range(n_tasks)}
    return rows, gold


def test_normalise_python_comments_docstrings_strings_blank_lines():
    src = "\n".join([
        "",
        "def f(x):",
        '    """Docstring here.',
        "",
        "    More docstring.",
        '    """',
        "    # a comment",
        '    s = "a # not a comment"  # trailing',
        "",
        "",
        "    return s",
        "",
    ])
    assert normalise_source(src) == 'def f(x):\n    s = "a # not a comment"\n    return s'


def test_normalise_python_prefixed_docstring_and_non_docstring_kept():
    src = 'def g():\n    r"""raw doc"""\n    x = """keep # me"""\n    return x\n'
    out = normalise_source(src)
    assert "raw doc" not in out
    assert 'x = """keep # me"""' in out


def test_normalise_dedents_uniform_block():
    src = "    a = 1\n    if a:\n        b = 2\n"
    assert normalise_source(src) == "a = 1\nif a:\n    b = 2"


def test_normalise_go_comments_and_markers_in_strings():
    src = "\n".join([
        "package main",
        "",
        "// comment here",
        "func f() string {",
        '    s := "http://x // not a comment"  // trailing',
        '    t := "/* keep */"',
        "    /* block",
        "       comment */",
        "    return s + t",
        "}",
    ])
    out = normalise_source(src, "go")
    assert "comment here" not in out
    assert "trailing" not in out
    assert "block" not in out
    assert '"http://x // not a comment"' in out
    assert '"/* keep */"' in out
    assert out.splitlines()[0] == "package main"


def test_normalise_rust_nested_block_and_char_literal():
    src = "fn f<'a>(s: &'a str) -> char { let c = '\"'; /* outer /* inner */ still */ c }"
    out = normalise_source(src, "rust")
    assert "inner" not in out and "still" not in out
    assert "'\"'" in out
    assert "&'a str" in out


def test_code_size_counts_after_normalisation():
    src = "x = 1  # three more tokens here\n\n\ny = 2\n"
    assert code_size(src) == 6


def test_code_size_injected_tokenizer():
    src = "ab  # comment\n"
    assert code_size(src, tokenizer=lambda s: list(s)) == 2
    assert code_size(src, tokenizer=lambda s: 42) == 42


def test_size_ratio_zero_gold_is_none():
    assert size_ratio("a b c", "# only a comment\n") is None
    assert size_ratio("a b", "a b c d") == pytest.approx(0.5)


def _half_case():
    return make_rows(base_fail=lambda t: t % 2, treat_fail=lambda t: t % 2,
                     treat_tokens=lambda t: 10 + (t % 3 - 1))


def test_equal_accuracy_half_tokens():
    rows, gold = _half_case()
    res = co_primary(rows, gold)
    assert res["n_tasks"] == 8
    assert res["pass"]["est"] == pytest.approx(0.0)
    assert res["pass"]["noninferior"] is True
    assert res["pass"]["p_noninf"] < 0.05
    assert res["size"]["ratio_est_geometric"] == pytest.approx(0.5, abs=0.02)
    assert res["size"]["p"] < 0.05
    assert res["size"]["superior"] is True
    assert "ONE-SIDED" in res["pass"]["test_noninf"]
    assert "TWO-SIDED" in res["size"]["test"]
    assert res["joint"]["est"] is not None and res["joint"]["est"] < 0
    assert res["failures_as_infinite"]["sensitivity_only"] is True
    rep = format_report(res)
    assert "NON-INFERIOR" in rep and "not a test of code quality" in rep.lower()


def test_ten_pp_worse_fails_noninferiority():
    drops = [1, 1, 2, 0, 1, 1, 2, 0]
    rows, gold = make_rows(treat_fail=lambda t: drops[t])
    res = co_primary(rows, gold, margin=0.05)
    assert res["pass"]["est"] == pytest.approx(-0.1)
    assert res["pass"]["noninferior"] is False
    assert res["pass"]["p_noninf"] >= 0.05
    assert "NOT NON-INFERIOR" in format_report(res)


def test_two_tasks_refused():
    rows, gold = make_rows(n_tasks=2)
    res = co_primary(rows, gold)
    assert res["pass"]["est"] is None
    assert res["size"]["log_ratio_est"] is None
    assert any("only 2 task" in n for n in res["notes"])
    assert "NOT ESTIMATED" in format_report(res)


def test_missing_baseline_refused():
    rows, gold = make_rows()
    for r in rows:
        if r["condition"] == BASE:
            r["condition"] = "c0010"
    res = co_primary(rows, gold)
    assert res["pass"]["est"] is None
    assert any("baseline" in n for n in res["notes"])


def test_all_treatment_failed():
    rows, gold = make_rows(treat_fail=lambda t: 10)
    res = co_primary(rows, gold)
    assert res["size"]["log_ratio_est"] is None
    assert any("no successful" in n for n in res["size"]["notes"])
    fai = res["failures_as_infinite"]
    assert fai["log_ratio_est"] is not None
    assert fai["sensitivity_only"] is True and fai["primary"] is False
    assert fai["ceiling_ratio"] == pytest.approx(2.0)
    assert fai["ratio_est_geometric"] == pytest.approx(2.0)
    assert fai["n_imputed"][TREAT] == 80
    assert res["pass"]["est"] == pytest.approx(-1.0)
    assert res["joint"]["est"] is None


def test_deterministic():
    rows, gold = _half_case()
    a = co_primary(rows, gold)
    b = co_primary(rows, gold)
    assert a == b
    assert format_report(a) == format_report(b)
    assert not any(isinstance(v, float) and math.isnan(v) for v in a["pass"].values())
