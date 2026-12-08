"""Publication figures for "Five Ways Prompt-Level Agent Evaluations Lie".

Four pure plotting functions. Each reads data already computed and passed in,
validates it, draws one figure and writes it to ``out_path``:

* ``fig_gate``        Figure 1: gate decomposition on public data
                      (inputs: ``sbaudit.gate_table`` and ``sbaudit.decompose`` dicts)
* ``fig_corner``      Figure 2: corner-cell mechanism
* ``fig_headroom``    Figure 3: floor / informative / ceiling tasks per instrument
* ``fig_replication`` Figure 4: original run vs same-index vs fresh-seed replication
* ``make_all``        draws all four into one directory

Design rules
------------
* Matplotlib only, Agg canvas, no pyplot and no display.
* Greyscale-safe: series differ by hatch, marker and linestyle, never by colour
  alone. The grey cycle and every other style setting live inside
  ``matplotlib.rc_context``, so global rcParams are never changed.
* Degenerate input (empty, zero counts, a zero total, non-finite values) raises
  ``ValueError`` before anything is drawn.
* Output is deterministic: dpi 200 and no timestamps in the metadata.

"Informative" tasks in Figure 3 are 1 <= k <= N-1, so the three segments
partition the tasks (k = N is the ceiling).
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
from cycler import cycler
from matplotlib import rc_context
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure

from .corner import OBSERVED_CORNER, POOLED_CORNER

__all__ = ["fig_gate", "fig_corner", "fig_headroom", "fig_replication", "make_all"]

DPI = 200
GREYS = ("0.0", "0.35", "0.6", "0.8")
_STYLE = {
    "axes.prop_cycle": cycler(color=list(GREYS)),
    "font.family": "DejaVu Sans",
    "font.size": 8,
    "axes.labelsize": 8,
    "axes.titlesize": 8,
    "legend.fontsize": 7,
    "xtick.labelsize": 7,
    "ytick.labelsize": 7,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "hatch.color": "black",
    "hatch.linewidth": 0.6,
    "svg.hashsalt": "skcompose-figures",
    "pdf.fonttype": 42,
}
_FORMATS = (".png", ".pdf", ".svg")
_EPS = 1e-12

# Estimated corner displacement of this project's own first run: the observed
# first all-off cell (3/74) minus the pooled all-off rate (13/149).
DEFAULT_OBSERVED_DELTA = (OBSERVED_CORNER[0] / OBSERVED_CORNER[1]
                          - POOLED_CORNER[0] / POOLED_CORNER[1])


def _norm(key: Any) -> str:
    return str(key).strip().lower().replace("_", " ").replace("-", " ")


def _pick(d: Mapping, aliases: Sequence[str], what: str) -> Any:
    nd = {_norm(k): v for k, v in d.items()}
    for a in aliases:
        if _norm(a) in nd:
            return nd[_norm(a)]
    raise ValueError(f"missing {what}: expected one of {list(aliases)}, "
                     f"got keys {sorted(map(str, d))}")


def _has(d: Mapping, aliases: Sequence[str]) -> bool:
    nd = {_norm(k) for k in d}
    return any(_norm(a) in nd for a in aliases)


def _finite(v: Any, what: str) -> float:
    if isinstance(v, bool):
        raise ValueError(f"{what} must be a number, got {v!r}")
    try:
        f = float(v)
    except (TypeError, ValueError):
        raise ValueError(f"{what} must be a number, got {v!r}") from None
    if not math.isfinite(f):
        raise ValueError(f"{what} must be finite, got {v!r}")
    return f


def _count(v: Any, what: str) -> int:
    f = _finite(v, what)
    if f < 0 or f != int(f):
        raise ValueError(f"{what} must be a non-negative integer count, got {v!r}")
    return int(f)


def _scalar(v: Any, what: str) -> float:
    if isinstance(v, Mapping):
        for key in ("estimate", "value", "pp", "mean"):
            if key in v:
                return _finite(v[key], what)
        raise ValueError(f"{what}: mapping has no 'estimate'/'value' field")
    return _finite(v, what)


def _unit_scale(units: str) -> float:
    if units == "fraction":
        return 100.0
    if units == "pp":
        return 1.0
    raise ValueError(f"units must be 'fraction' or 'pp', got {units!r}")


def _check_path(out_path: Any) -> Path:
    p = Path(out_path)
    if p.suffix.lower() not in _FORMATS:
        raise ValueError(f"output must end in one of {_FORMATS}, got {str(p)!r}")
    return p


def _new_figure(size: tuple[float, float]) -> Figure:
    fig = Figure(figsize=size)
    FigureCanvasAgg(fig)
    return fig


def _save(fig: Figure, p: Path) -> Path:
    p.parent.mkdir(parents=True, exist_ok=True)
    meta = {"CreationDate": None} if p.suffix.lower() == ".pdf" else {"Date": None}
    fig.savefig(p, dpi=DPI, metadata=meta)
    return p


_CONDITIONS = (
    ("with skills", ("with skills", "with", "skills", "with skill")),
    ("without skills", ("without skills", "without", "no skills", "none", "baseline")),
)
_COMPLETED = ("completed", "complete", "finished", "n completed")
_TIMED_OUT = ("timed out", "timeout", "timeouts", "n timed out", "n timeout")
_TERMS = (
    ("gate", ("gate", "gate term", "completion")),
    ("answering", ("answering", "answer", "answering term", "conditional")),
    ("interaction", ("interaction", "interaction term", "cross")),
)
_TOTAL = ("total", "total lift", "lift")


def fig_gate(gate: Mapping, decomp: Mapping, out_path: Any, *,
             decomp_units: str = "fraction") -> Path:
    """Figure 1: completion split per condition, then the terms of the lift.

    ``gate``: {condition: {completed, timed_out}}. ``decomp``: {gate, answering,
    interaction[, total]}, already computed by ``sbaudit.decompose``; the terms
    are drawn as given and never recomputed. ``decomp_units`` is 'fraction'
    (rates in 0-1, drawn in pp) or 'pp'.
    """
    p = _check_path(out_path)
    if not isinstance(gate, Mapping) or not gate:
        raise ValueError("gate table is empty or not a mapping")
    if not isinstance(decomp, Mapping) or not decomp:
        raise ValueError("decomposition is empty or not a mapping")
    bars: list[tuple[str, int, int]] = []
    for label, aliases in _CONDITIONS:
        row = _pick(gate, aliases, f"condition {label!r}")
        if not isinstance(row, Mapping):
            raise ValueError(f"condition {label!r} must be a mapping with counts")
        c = _count(_pick(row, _COMPLETED, f"{label!r} completed count"), f"{label!r} completed")
        t = _count(_pick(row, _TIMED_OUT, f"{label!r} timed-out count"), f"{label!r} timed out")
        if c + t == 0:
            raise ValueError(f"condition {label!r} has zero trials")
        bars.append((label, c, t))
    scale = _unit_scale(decomp_units)
    terms = [(name, _scalar(_pick(decomp, al, f"term {name!r}"), name) * scale)
             for name, al in _TERMS]
    if _has(decomp, _TOTAL):
        total = _scalar(_pick(decomp, _TOTAL, "total"), "total") * scale
    else:
        total = sum(v for _, v in terms)
    if abs(total) < _EPS:
        raise ValueError("total lift is zero; shares of the lift are undefined")

    with rc_context(_STYLE):
        fig = _new_figure((7.2, 3.1))
        gs = fig.add_gridspec(1, 2, width_ratios=(1.7, 1.0), wspace=0.5)
        ax = fig.add_subplot(gs[0])
        bx = fig.add_subplot(gs[1])

        ys = np.arange(len(bars))[::-1].astype(float)
        nmax = max(c + t for _, c, t in bars)
        for i, (y, (label, c, t)) in enumerate(zip(ys, bars)):
            n = c + t
            ax.barh(y, c, height=0.55, color="0.82", edgecolor="black", linewidth=0.6,
                    label="completed" if i == 0 else None)
            ax.barh(y, t, left=c, height=0.55, color="white", edgecolor="black", linewidth=0.6,
                    hatch="////", label="timed out" if i == 0 else None)
            box = dict(facecolor="white", edgecolor="none", pad=0.6)
            if c > 0:
                ax.text(c / 2, y, str(c), ha="center", va="center", fontsize=7, bbox=box)
            if t > 0:
                ax.text(c + t / 2, y, str(t), ha="center", va="center", fontsize=7, bbox=box)
            ax.text(n + 0.02 * nmax, y, f"n = {n}\n{100.0 * t / n:.1f}% timed out",
                    ha="left", va="center", fontsize=7)
        ax.set_yticks(ys)
        ax.set_yticklabels([b[0] for b in bars])
        ax.set_xlim(0, nmax * 1.55)
        ax.set_ylim(-0.6, len(bars) - 0.4)
        ax.set_xlabel("trials (count)")
        ax.legend(loc="lower center", bbox_to_anchor=(0.4, 1.0), ncol=2, frameon=False)

        xs = np.arange(len(terms))
        styles = (("0.85", ""), ("white", "\\\\\\\\"), ("0.6", "...."))
        vals = [v for _, v in terms]
        lo, hi = min(0.0, min(vals)), max(0.0, max(vals))
        span = (hi - lo) or abs(total) or 1.0
        for x, (name, v), (fc, h) in zip(xs, terms, styles):
            bx.bar(x, v, width=0.6, color=fc, edgecolor="black", linewidth=0.6, hatch=h)
            off = 0.04 * span
            bx.text(x, v + (off if v >= 0 else -off),
                    f"{v:+.2f} pp\n{100.0 * v / total:.0f}% of lift",
                    ha="center", va="bottom" if v >= 0 else "top", fontsize=7)
        bx.axhline(0.0, color="black", linewidth=0.6)
        bx.set_xticks(xs)
        bx.set_xticklabels([name for name, _ in terms])
        bx.set_ylim(lo - (0.45 if lo < 0 else 0.05) * span, hi + 0.45 * span)
        bx.set_ylabel("contribution to total lift (pp)")
        bx.set_title(f"terms of the total lift ({total:+.2f} pp)")

        n_all = sum(c + t for _, c, t in bars)
        fig.text(0.01, 0.015,
                 "Reanalysis of published public data (no new measurements). "
                 f"N = {n_all} trials: "
                 + ", ".join(f"{b[0]} n = {b[1] + b[2]}" for b in bars) + ".",
                 ha="left", va="bottom", fontsize=7)
        fig.subplots_adjust(left=0.13, right=0.98, bottom=0.24, top=0.86)
        return _save(fig, p)


_SERIES = (
    ("mean_main", "pooled main effect", "o", "black"),
    ("all_vs_none", "all-on minus none", "s", "white"),
    ("corner_free", "corner-free estimate", "^", "0.6"),
)


def _row_value(r: Mapping, key: str, i: int) -> float:
    s = r.get("shift")
    if isinstance(s, Mapping) and key in s:
        return _finite(s[key], f"row {i} shift[{key!r}]")
    if key in r:
        return _finite(r[key], f"row {i} {key!r}")
    raise ValueError(f"shift table row {i} has no {key!r}")


def _infer_k(r: Mapping, k: int | None) -> int:
    if k is not None:
        return int(k)
    ts = r.get("theory_shift")
    if isinstance(ts, Mapping) and isinstance(ts.get("main_effects"), (list, tuple)):
        return len(ts["main_effects"])
    if isinstance(r.get("main_effects"), (list, tuple)):
        return len(r["main_effects"])
    return 4


def _fpr_of(item: Mapping) -> float | None:
    for key in ("fpr95", "fpr"):
        if key in item:
            return item[key]
    st = item.get("statistics")
    if isinstance(st, Mapping) and isinstance(st.get("all_vs_none"), Mapping):
        return st["all_vs_none"].get("fpr95")
    return None


def _nsims_of(item: Mapping) -> Any:
    if "n_sims" in item:
        return item["n_sims"]
    cfg = item.get("config")
    if isinstance(cfg, Mapping):
        return cfg.get("n_sims")
    return None


def _fpr_points(fpr: Any, rows: Sequence[Mapping]) -> list[tuple[float, float, int | None]]:
    if fpr is None:
        src = [r for r in rows if _fpr_of(r) is not None]
        if not src:
            raise ValueError(
                "fig_corner needs the false-positive rate of the all-on-versus-none "
                "contrast: pass fpr=[{'delta': d, 'fpr95': f, 'n_sims': n}, ...]")
    else:
        src = list(fpr)
        if not src:
            raise ValueError("fpr sequence is empty")
    pts = []
    for i, item in enumerate(src):
        if isinstance(item, Mapping):
            if "delta" not in item:
                raise ValueError(f"fpr entry {i} has no 'delta'")
            d, f, n = item["delta"], _fpr_of(item), _nsims_of(item)
            if f is None:
                raise ValueError(f"fpr entry {i} has no 'fpr95'")
        elif isinstance(item, (tuple, list)) and len(item) in (2, 3):
            d, f = item[0], item[1]
            n = item[2] if len(item) == 3 else None
        else:
            raise ValueError(f"fpr entry {i} must be a mapping or a tuple")
        d = _finite(d, f"fpr entry {i} delta")
        f = _finite(f, f"fpr entry {i} rate")
        if not 0.0 <= f <= 1.0:
            raise ValueError(f"fpr entry {i}: rate must be in [0, 1], got {f}")
        n = None if n is None else _count(n, f"fpr entry {i} n_sims")
        if n == 0:
            raise ValueError(f"fpr entry {i}: n_sims is zero")
        pts.append((d, f, n))
    pts.sort(key=lambda t: t[0])
    return pts


def fig_corner(shift_table: Sequence[Mapping], out_path: Any, fpr: Any = None, *,
               observed_delta: float | None = None, n_tasks: int | None = None,
               k: int | None = None) -> Path:
    """Figure 2: how a displaced corner moves estimates, and the false-positive rate.

    ``shift_table`` is ``corner.corner_shift_table``'s rows (deltas as
    fractions). ``fpr`` gives the all-on-versus-none false-positive rate per
    delta as mappings with ``delta`` and ``fpr95`` (optionally ``n_sims``), or
    ``(delta, fpr[, n_sims])`` tuples; it may be omitted only when the rows
    already carry ``fpr95``. ``observed_delta`` defaults to 3/74 - 13/149.
    """
    p = _check_path(out_path)
    if shift_table is None or isinstance(shift_table, (str, bytes)) or len(shift_table) == 0:
        raise ValueError("shift table is empty")
    rows = list(shift_table)
    for i, r in enumerate(rows):
        if not isinstance(r, Mapping) or "delta" not in r:
            raise ValueError(f"shift table row {i} must be a mapping with a 'delta'")
    data = sorted(((_finite(r["delta"], f"row {i} delta"),
                    [_row_value(r, key, i) for key, *_ in _SERIES])
                   for i, r in enumerate(rows)), key=lambda t: t[0])
    if len({d for d, _ in data}) < 2:
        raise ValueError("shift table needs at least two distinct displacements")
    kk = _infer_k(rows[0], k)
    if kk < 1:
        raise ValueError(f"k must be >= 1, got {kk}")
    pts = _fpr_points(fpr, rows)
    obs = DEFAULT_OBSERVED_DELTA if observed_delta is None else _finite(
        observed_delta, "observed_delta")
    if n_tasks is not None:
        n_tasks = _count(n_tasks, "n_tasks")
        if n_tasks == 0:
            raise ValueError("n_tasks is zero")

    x = np.array([d for d, _ in data]) * 100.0
    Y = np.array([v for _, v in data]) * 100.0
    xf = np.array([d for d, _, _ in pts]) * 100.0
    yf = np.array([f for _, f, _ in pts]) * 100.0
    ns = [n for _, _, n in pts]
    xl = max(10.0, float(np.max(np.abs(np.concatenate([x, xf, [obs * 100.0]]))))) + 0.5

    with rc_context(_STYLE):
        fig = _new_figure((7.2, 3.2))
        gs = fig.add_gridspec(1, 2, wspace=0.35)
        ax = fig.add_subplot(gs[0])
        bx = fig.add_subplot(gs[1], sharex=ax)

        xline = np.array([-xl, xl])
        theory = ((-1.0 / 2 ** (kk - 1), f"\u22121/{2 ** (kk - 1)}"), (-1.0, "\u22121"), (0.0, "0"))
        for j, (slope, lab) in enumerate(theory):
            ax.plot(xline, slope * xline, linestyle="--", color="0.5", linewidth=0.8,
                    label="theoretical slopes" if j == 0 else None, zorder=1)
            ax.text(-xl * 0.97, -slope * xl * 0.97, f"slope {lab}", fontsize=6, ha="left",
                    va="bottom", color="0.3")
        for col, (key, label, mk, fc) in enumerate(_SERIES):
            ax.plot(x, Y[:, col], linestyle="none", marker=mk, markersize=4.5,
                    markerfacecolor=fc, markeredgecolor="black", markeredgewidth=0.7,
                    label=label, zorder=3)
        ax.axhline(0.0, color="black", linewidth=0.4)
        ax.set_xlim(-xl, xl)
        ax.set_xticks([-10, -5, 0, 5, 10])
        ax.set_xlabel("corner displacement \u03b4 (pp)")
        ax.set_ylabel("shift in estimate (pp)")
        ax.set_title("estimates under a planted null")
        ax.legend(loc="upper right", frameon=False)

        if all(n is not None for n in ns):
            err = 1.96 * np.sqrt(yf / 100.0 * (1 - yf / 100.0) / np.array(ns, dtype=float)) * 100.0
        else:
            err = None
        bx.errorbar(xf, yf, yerr=err, fmt="o-", color="black", markerfacecolor="white",
                    markersize=4, linewidth=0.9, capsize=2, label="all-on minus none")
        bx.axhline(5.0, linestyle="--", color="0.4", linewidth=0.8, label="nominal 5 %")
        bx.axvline(obs * 100.0, linestyle=":", color="black", linewidth=0.8)
        if xf.size >= 2:
            bx.plot([obs * 100.0], [float(np.interp(obs * 100.0, xf, yf))], linestyle="none",
                    marker="*", markersize=9, markerfacecolor="0.6", markeredgecolor="black",
                    label=f"estimated \u03b4 of own run ({obs * 100.0:+.1f} pp)")
        top = float(np.max(yf + (err if err is not None else 0.0)))
        bx.set_ylim(0.0, max(top, 5.0) * 1.25)
        bx.set_xlabel("corner displacement \u03b4 (pp)")
        bx.set_ylabel("false-positive rate at 95 % (%)")
        bx.set_title("rejections of a true null")
        bx.legend(loc="upper center", frameon=False)

        note = f"Planted null, k = {kk} factors, {len(data)} displacements"
        if n_tasks is not None:
            note += f", n = {n_tasks} tasks"
        if all(n is not None for n in ns) and len(set(ns)) == 1:
            note += f"; rates from {ns[0]} simulations per \u03b4"
        elif any(n is not None for n in ns):
            note += (f"; rates from {min(n for n in ns if n)}\u2013"
                     f"{max(n for n in ns if n)} simulations per \u03b4")
        else:
            note += f"; {len(pts)} rate points"
        fig.text(0.01, 0.015, note + ".", ha="left", va="bottom", fontsize=7)
        fig.subplots_adjust(left=0.08, right=0.98, bottom=0.22, top=0.9)
        return _save(fig, p)


_SEGMENTS = (
    ("floor (k = 0)", "0.55", "xxxx"),
    ("informative (1 \u2264 k \u2264 N\u22121)", "white", ""),
    ("ceiling (k = N)", "0.85", "...."),
)


def _instrument(label: str, spec: Any) -> tuple[np.ndarray, int]:
    if isinstance(spec, Mapping):
        counts = next((spec[k] for k in ("counts", "successes", "k") if k in spec), None)
        n_att = next((spec[k] for k in ("n", "N", "attempts", "n_attempts", "seeds")
                      if k in spec), None)
        if counts is None or n_att is None:
            raise ValueError(f"instrument {label!r}: need 'counts' and 'n' (attempts per task)")
    elif (isinstance(spec, (tuple, list)) and len(spec) == 2
          and not isinstance(spec[0], (int, float, np.integer, np.floating))):
        counts, n_att = spec
    else:
        raise ValueError(f"instrument {label!r}: pass {{'counts': [...], 'n': N}} or (counts, N)")
    n_att = _count(n_att, f"instrument {label!r} attempts per task")
    if n_att < 1:
        raise ValueError(f"instrument {label!r}: attempts per task must be >= 1")
    if counts is None or isinstance(counts, (str, bytes)):
        raise ValueError(f"instrument {label!r}: counts must be a sequence")
    ks = [_count(v, f"instrument {label!r} task {i}") for i, v in enumerate(list(counts))]
    if not ks:
        raise ValueError(f"instrument {label!r}: no tasks")
    bad = [v for v in ks if v > n_att]
    if bad:
        raise ValueError(f"instrument {label!r}: success counts {bad[:3]} exceed N = {n_att}")
    return np.array(ks, dtype=int), n_att


def fig_headroom(per_instrument_counts: Mapping[str, Any], out_path: Any) -> Path:
    """Figure 3: tasks at the floor, informative, and at the ceiling, per instrument.

    ``per_instrument_counts``: {instrument: {'counts': per-task k, 'n': N}}, order
    preserved. The same suite measured on two models is the point: headroom is a
    property of the (suite, model) pair.
    """
    p = _check_path(out_path)
    if not isinstance(per_instrument_counts, Mapping) or not per_instrument_counts:
        raise ValueError("per-instrument counts are empty or not a mapping")
    cols = []
    for label, spec in per_instrument_counts.items():
        ks, n_att = _instrument(str(label), spec)
        floor = int(np.sum(ks == 0))
        ceil = int(np.sum(ks == n_att))
        info = int(ks.size - floor - ceil)
        rate = float(ks.sum()) / (ks.size * n_att)
        cols.append((str(label), (floor, info, ceil), ks.size, n_att, rate))

    with rc_context(_STYLE):
        fig = _new_figure((3.2 + 1.3 * len(cols), 3.4))
        ax = fig.add_subplot(1, 1, 1)
        xs = np.arange(len(cols), dtype=float)
        tmax = max(c[2] for c in cols)
        for j, (seg, fc, h) in enumerate(_SEGMENTS):
            vals = np.array([c[1][j] for c in cols], dtype=float)
            bottoms = np.array([sum(c[1][:j]) for c in cols], dtype=float)
            ax.bar(xs, vals, bottom=bottoms, width=0.55, color=fc, edgecolor="black",
                   linewidth=0.6, hatch=h, label=seg)
            for x, v, b in zip(xs, vals, bottoms):
                if v > 0:
                    ax.text(x, b + v / 2, str(int(v)), ha="center", va="center", fontsize=7,
                            bbox=dict(facecolor="white", edgecolor="none", pad=0.6))
        for x, (label, _, t, n_att, rate) in zip(xs, cols):
            ax.text(x, t + 0.03 * tmax,
                    f"pooled pass rate {100.0 * rate:.1f}%\nn = {t} tasks \u00d7 N = {n_att}",
                    ha="center", va="bottom", fontsize=7)
        ax.set_xticks(xs)
        ax.set_xticklabels([c[0] for c in cols])
        ax.set_xlim(-0.6, len(cols) - 0.4)
        ax.set_ylim(0, tmax * 1.3)
        ax.set_ylabel("tasks (count)")
        ax.set_xlabel("instrument (same task suite)")
        ax.legend(loc="upper left", bbox_to_anchor=(1.01, 1.0), frameon=False)
        fig.subplots_adjust(left=0.12, right=0.62, bottom=0.15, top=0.95)
        return _save(fig, p)


_MARKERS = ("o", "s", "D", "^", "v", "P")


def fig_replication(estimates: Sequence[Sequence[Any]], out_path: Any, *,
                    units: str = "pp") -> Path:
    """Figure 4: the project's own headline and its two replications.

    ``estimates``: ``(label, estimate, lo, hi[, n_tasks])`` top to bottom.
    The point of the figure is that the same-index replication reproduced the
    original almost exactly while the fresh-seed one did not.
    """
    p = _check_path(out_path)
    if estimates is None or isinstance(estimates, (str, bytes)) or len(estimates) == 0:
        raise ValueError("no estimates given")
    scale = _unit_scale(units)
    items = []
    for i, e in enumerate(estimates):
        if not isinstance(e, (tuple, list)) or len(e) not in (4, 5):
            raise ValueError(f"estimate {i} must be (label, estimate, lo, hi[, n_tasks])")
        label = str(e[0]).strip()
        if not label:
            raise ValueError(f"estimate {i} has an empty label")
        est, lo, hi = (_finite(v, f"estimate {label!r}") * scale for v in e[1:4])
        if not lo <= est <= hi:
            raise ValueError(f"estimate {label!r}: need lo <= estimate <= hi, got {lo}, {est}, {hi}")
        n = None
        if len(e) == 5 and e[4] is not None:
            n = _count(e[4], f"estimate {label!r} n")
            if n == 0:
                raise ValueError(f"estimate {label!r}: n is zero")
        items.append((label, est, lo, hi, n))

    lo_all = min(0.0, min(it[2] for it in items))
    hi_all = max(0.0, max(it[3] for it in items))
    span = (hi_all - lo_all) or 1.0

    with rc_context(_STYLE):
        fig = _new_figure((6.4, 1.2 + 0.55 * len(items)))
        ax = fig.add_subplot(1, 1, 1)
        ys = np.arange(len(items))[::-1].astype(float)
        for i, (y, (label, est, lo, hi, n)) in enumerate(zip(ys, items)):
            ax.errorbar([est], [y], xerr=[[est - lo], [hi - est]],
                        fmt=_MARKERS[i % len(_MARKERS)], color="black",
                        markerfacecolor="black" if i % 2 == 0 else "white",
                        markersize=5, linewidth=1.0, capsize=3)
            txt = f"{est:+.2f} [{lo:+.2f}, {hi:+.2f}]" + (f", n = {n} tasks" if n else "")
            ax.text(hi + 0.03 * span, y, txt, ha="left", va="center", fontsize=7)
        ax.axvline(0.0, linestyle="--", color="0.4", linewidth=0.8)
        ax.set_yticks(ys)
        ax.set_yticklabels([it[0] for it in items])
        ax.set_ylim(-0.6, len(items) - 0.4)
        ax.set_xlim(lo_all - 0.08 * span, hi_all + 0.75 * span)
        ax.set_xlabel("all-on minus none (pp), estimate and 95 % interval")
        ax.set_title("all-on versus none: original run and replications")
        fig.subplots_adjust(left=0.3, right=0.98,
                            bottom=0.62 / (1.2 + 0.55 * len(items)) + 0.12, top=0.86)
        return _save(fig, p)


_REQUIRED = ("gate", "decomp", "shift_table", "per_instrument_counts", "estimates")
_OPTIONAL = ("fpr", "observed_delta", "n_tasks", "k", "decomp_units", "units", "fmt")


def make_all(out_dir: Any, **inputs: Any) -> list[Path]:
    """Write all four figures to ``out_dir``; return the paths in figure order.

    Required inputs: gate, decomp, shift_table, per_instrument_counts, estimates.
    Optional: fpr, observed_delta, n_tasks, k, decomp_units, units, fmt.
    """
    missing = [k for k in _REQUIRED if k not in inputs]
    if missing:
        raise ValueError(f"make_all is missing inputs: {missing}")
    unknown = sorted(set(inputs) - set(_REQUIRED) - set(_OPTIONAL))
    if unknown:
        raise ValueError(f"make_all got unknown inputs: {unknown}")
    fmt = str(inputs.get("fmt", "png")).lstrip(".").lower()
    if f".{fmt}" not in _FORMATS:
        raise ValueError(f"fmt must be one of {_FORMATS}, got {fmt!r}")
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    return [
        fig_gate(inputs["gate"], inputs["decomp"], out / f"fig1_gate.{fmt}",
                 decomp_units=inputs.get("decomp_units", "fraction")),
        fig_corner(inputs["shift_table"], out / f"fig2_corner.{fmt}", inputs.get("fpr"),
                   observed_delta=inputs.get("observed_delta"), n_tasks=inputs.get("n_tasks"),
                   k=inputs.get("k")),
        fig_headroom(inputs["per_instrument_counts"], out / f"fig3_headroom.{fmt}"),
        fig_replication(inputs["estimates"], out / f"fig4_replication.{fmt}",
                        units=inputs.get("units", "pp")),
    ]
