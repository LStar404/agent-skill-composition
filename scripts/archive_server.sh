#!/usr/bin/env bash
# Build the server-side archive for the skill-composition study.
#
# Layout produced under $HOME/research/archive/<TAG>/:
#   README.txt          how to restore and what each part is
#   MANIFEST.txt        sha256 checksums, row counts, git commit
#   repo/skc.bundle     complete git history (git bundle --all) at the tagged commit
#   docs/               the research assets, browsable without git
#   data/<run>/         results.jsonl + trajectories for every run
#   analysis/           generated reports and the screening selections
#
# Workspaces are deliberately EXCLUDED: they are build/scratch directories
# (scr_rust alone was 2.1 GB of cargo target files) and every one is
# reproducible from the committed configs.
set -euo pipefail

TAG="${1:-v1.0}"
STAMP="${2:-$(date -u +%Y%m%d)}"
ROOT="$HOME/research"
DEST="$ROOT/archive/skc-${TAG}-${STAMP}"
REPO="$ROOT/skc"

echo "==> archive destination: $DEST"
mkdir -p "$DEST"/{repo,docs,data,analysis}

echo "==> git bundle (complete history)"
cd "$REPO"
git bundle create "$DEST/repo/skc.bundle" --all
git rev-parse "$TAG" > "$DEST/repo/tag-commit.txt" 2>/dev/null || git rev-parse HEAD > "$DEST/repo/tag-commit.txt"
git log -1 --format='%H %ad %s' --date=iso > "$DEST/repo/HEAD.txt"
git status --porcelain > "$DEST/repo/working-tree-status.txt"

echo "==> research assets"
for f in LITERATURE.md HYPOTHESES.md RESEARCH_LOG.md EXPERIMENTS.md RESULTS.md \
         THEORY.md FAILURES.md ROADMAP.md README.md PAPER.md PREREGISTRATION.md \
         REPRODUCE.md RELEASE.md; do
    if [ -f "$f" ]; then cp -p "$f" "$DEST/docs/"; fi
done

echo "==> run data (results.jsonl + trajectories, no workspaces)"
for d in "$ROOT"/runs/*/; do
    name=$(basename "$d")
    if [ -f "$d/results.jsonl" ]; then
        mkdir -p "$DEST/data/$name"
        cp -p "$d/results.jsonl" "$DEST/data/$name/"
        [ -d "$d/trajectories" ] && cp -rp "$d/trajectories" "$DEST/data/$name/"
    fi
done

echo "==> analysis reports"
for f in "$ROOT"/runs/screen_*.json "$ROOT"/runs/screen_selected_*.txt \
         "$ROOT"/runs/turncap_report.json; do
    [ -f "$f" ] && cp -p "$f" "$DEST/analysis/"
done
if [ -f "$REPO/results/full_report.json" ]; then cp -p "$REPO/results/full_report.json" "$DEST/analysis/"; fi

echo "==> manifest"
{
    echo "skill-composition study archive"
    echo "tag:            $TAG"
    echo "tag commit:     $(cat "$DEST/repo/tag-commit.txt")"
    echo "created (UTC):  $(date -u +%Y-%m-%dT%H:%M:%SZ)"
    echo "host:           $(hostname)"
    echo
    echo "== rollout totals per run =="
    total=0
    for d in "$DEST"/data/*/; do
        n=$(wc -l < "$d/results.jsonl")
        printf "%-24s %6s\n" "$(basename "$d")" "$n"
        total=$((total + n))
    done
    echo "TOTAL                    $total"
    echo
    echo "== trajectories =="
    find "$DEST/data" -path "*/trajectories/*" -type f | wc -l | awk '{print "files:", $1}'
    du -sh "$DEST/data" | awk '{print "size:", $1}'
    echo
    echo "== sha256 =="
    ( cd "$DEST" && find . -type f ! -name MANIFEST.txt -print0 | sort -z | xargs -0 sha256sum )
} > "$DEST/MANIFEST.txt"

cat > "$DEST/README.txt" <<'EOT'
skill-composition study — server-side archive
=============================================

What this is
------------
A self-contained copy of everything needed to audit or rebuild the study:
the complete git history, the research documents, and every rollout record
including the full agent trajectories. It is intended to survive the loss of
this working directory and of the GitHub remote.

What is NOT here
----------------
`workspaces/` directories. They are per-rollout scratch trees (the Rust
screening run alone held 2.1 GB of cargo target files) and every one is
regenerated from the committed configs by `tasks.materialize`. Deleting them
loses no measurement.

Restore the code
----------------
    git clone repo/skc.bundle skc
    cd skc
    git checkout $(cat ../repo/tag-commit.txt)

Restore the results into the code tree
--------------------------------------
    cp -r data/<run>/results.jsonl skc/results/...     # or point the analysis at them directly

Reproduce the headline number
-----------------------------
    cd skc && PYTHONPATH=src python -m skcompose.analysis.report \
        --results <archive>/data/main_s0/results.jsonl \
        --results <archive>/data/main_s1/results.jsonl \
        --factors prove,root,subtract,tester \
        --tasks results/test_tasks.txt --cells 16 --seeds 3

Expect: pooled +1.17 pp, se 0.72, 90 % CI [-0.07, +2.40], TOST EQUIVALENT.

Layout
------
  repo/skc.bundle        complete git history (fetch/clone from it)
  repo/tag-commit.txt    the frozen commit
  docs/                  the 13 research assets as they stood at the tag
  data/<run>/            results.jsonl (one JSON object per rollout) + trajectories
  analysis/              generated reports and the screening selections
  MANIFEST.txt           sha256 for every file, per-run row counts

Per-rollout record
------------------
Each results.jsonl line carries task, condition, seed, success, turns, token
counts, the behavioural probes, the stop reason, n_truncated, the control
layer actually injected, and the exact sampler parameters. Trajectories hold
the full turn-by-turn transcript including every bash command and observation.
EOT

echo "==> sizes"
du -sh "$DEST"
du -sh "$DEST"/*
echo "==> done: $DEST"
