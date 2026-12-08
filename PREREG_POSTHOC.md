# Post hoc analysis rule — corner-cell re-measurement (`v1.1`)

**Committed before the runs below finished.** This file is the pre-specified analysis for a *post hoc* re-measurement. It is not a new confirmatory test, and it does not replace the pre-registered result in [RESULTS.md](RESULTS.md) §2, which stands as committed in `PREREGISTRATION.md`.

## Why this re-measurement exists

§14 of [RESULTS.md](RESULTS.md) established that the pre-registered per-document estimate is unusually sensitive to one cell. In a task-blocked $2^4$ factorial every cell carries weight $\pm 1/8$ in every contrast, and the two **heaviest-weight** cells for the per-document slope are the all-off cell `c0000` and the all-on cell `c1111`. The main run drew `c0000` at **3/74 (4.05 %)**, the lowest of five independent measurements of that condition, and the §14 sensitivity table shows the headline moving from +1.17 pp to +0.58 pp as the corner is set to 8.72 %, and to 0.00 pp at 13.33 %.

The first recommendation in §16 is: *measure the heavy cells on a larger sample than the rest of the grid.* This document commits the rule for doing so.

## Design

Both heaviest-weight cells, measured symmetrically:

| run | conditions | seed indices | rollouts |
|---|---|---|---|
| `corner_s0`, `corner_s1` | `c0000` | 0–11 | 300 |
| `cornerctl_s0`, `cornerctl_s1` | `c1111` | 0–11 | 300 |

Configuration identical to the main run (`max_turns` 16, `bash_timeout` 60, same frozen preamble, same 25 frozen test tasks, same corpus). Replicas: shard 0 on port 8000, shard 1 on port 8001, task split as in the main run.

**Why both cells and not only the low one.** Re-measuring only the cell already known to have drawn low would be selection on the outcome, and regression to the mean would push the estimate in a single predictable direction. Both cells carry the same weight, so measuring both is the symmetric choice; it also neutralises the "you went looking for the cell that made your number small" objection.

## Analysis rule, fixed now

1. **Replay caveat.** Reusing a seed index replays **92.6 %** of the same outcomes (measured on 149 shared `(task, condition, seed)` keys between the main run and the replication). Therefore only **seed indices 6–11** are treated as fresh draws here: indices 0–2 overlap the main run, and 3–5 overlap the replication.

2. **One observation per key.** Each `(task, condition, seed)` key enters exactly once. Repeat measurements of a key are used only to estimate the replay agreement, never as extra data.

3. **Primary quantity:** the **corner-pinned per-document estimate** — the pre-registered estimator re-evaluated with `c0000` set to its pooled rate from the fresh draws of this run.

4. **Reported inputs, not derived claims:** the measured `c0000` rate and its interval; the measured `c1111` rate and its interval; a Fisher test of the main run's 3/74 against the new `c0000` draws; and the pooled rates.

5. **Cross-check:** the corner-free estimate (main effects plus all two-way terms fitted on the 15 non-corner cells), which does not use `c0000` at all. Its value is **+0.32 pp** and does not depend on this run.

6. **The crossing point, stated in advance.** The corner-pinned estimate equals the corner-free +0.32 pp exactly when the corner's true rate is $4.05 + 8 \times (1.17 - 0.32) = \mathbf{10.85\ \%}$. The per-document estimate is a fixed linear function of the corner rate with slope $-1/8$ per unit of probability. Nothing is being searched for: the mapping is arithmetic and was written down before the measurement.

7. **Reported whichever way it moves.** If the new `c0000` rate comes in at or below 4 %, the corner-pinned estimate goes **up**, and that is reported with the same prominence.

8. **Sensitivity, reported as such:** the same quantities using all 12 seed indices (which include the ~7 % non-replaying overlap), and the dedicated runs alone.

## What this cannot establish

- It is **post hoc**, on tasks and configurations already used. It is not confirmatory and cannot create a new positive result.
- It cannot distinguish "the corner was unlucky" from "the corner's rate is genuinely near 4 %" beyond what its own interval supports.
- It does not test content versus length, interactions, ordering or cross-model transfer. Those remain open per [ROADMAP.md](ROADMAP.md).

## Status

| item | state |
|---|---|
| `corner_s0`/`corner_s1` (`c0000`, seeds 0–11) | launched, running |
| `cornerctl_s0`/`cornerctl_s1` (`c1111`, seeds 0–11) | launched after this file was committed |
| analysis rule | **this file, committed before either run finished** |
