#!/usr/bin/env bash
# Build the server-side archive for the skill-composition study (v2).
#
# Usage:  bash archive_server.sh [TAG] [STAMP]
#
# Layout produced under $HOME/research/archive/skc-<TAG>-<STAMP>/:
#   README.txt            how to restore and what each part is
#   MANIFEST.txt          tag/commit, row counts, sizes, sha256 of every file
#   SECRETS_SCAN.txt      result of the credential-shaped-string scan
#   repo/                 skc.bundle (git bundle --all) + tag commit + git log/status
#   docs/                 the research assets as they stood at the tag
#   data/<run>/           results.jsonl, trajectories/, workspaces.tar.gz
#                         (workspaces WITHOUT cargo target/ build trees)
#   analysis/             generated reports and the screening selections
#   env/                  versions, pip freeze, nvidia-smi, model configs, vLLM /v1/models
#   provenance/           presync-* snapshots, server-only configs
#
# This script only READS $HOME/research/skc and $HOME/research/runs.
# It never runs git clean / checkout / reset and never writes into those trees.
set -uo pipefail
shopt -s nullglob
export LC_ALL=C
export GIT_OPTIONAL_LOCKS=0

TAG="${1:-v1.0}"
STAMP="${2:-$(date -u +%Y%m%d)}"
ROOT="$HOME/research"
REPO="$ROOT/skc"
RUNS="$ROOT/runs"
VENV="$ROOT/.venv10"
MODELS="$ROOT/models"
DEST="$ROOT/archive/skc-${TAG}-${STAMP}"

DOC_FILES=(LITERATURE.md HYPOTHESES.md RESEARCH_LOG.md EXPERIMENTS.md RESULTS.md
           THEORY.md FAILURES.md ROADMAP.md README.md PAPER.md PREREGISTRATION.md
           PREREG_POSTHOC.md REPRODUCE.md RELEASE.md)
KNOWN_SERVER_ONLY_CONFIGS=(configs/screen_go_b.yaml configs/screen_rust_topup.yaml)
VLLM_PORTS=(8000 8001)

SECRET_RE='(^|[^A-Za-z0-9_-])(sk-[A-Za-z0-9_-]{20,}|AKIA[0-9A-Z]{16}|ghp_[A-Za-z0-9]{30,}|hf_[A-Za-z0-9]{30,})|-----BEGIN ([A-Z0-9]+ )*PRIVATE KEY-----'

WARNINGS=0
ERRORS=0
warn()  { echo "    WARN: $*" >&2; WARNINGS=$((WARNINGS + 1)); }
error() { echo "    ERROR: $*" >&2; ERRORS=$((ERRORS + 1)); }
have()  { command -v "$1" >/dev/null 2>&1; }
utc()   { date -u +%Y-%m-%dT%H:%M:%SZ; }
run_to() {
    local secs="$1"; shift
    if have timeout; then timeout "$secs" "$@"; else "$@"; fi
}

echo "==> archive destination: $DEST"
if ! mkdir -p "$DEST"/{repo,docs,data,analysis,env,provenance}; then
    echo "ERROR: cannot create $DEST" >&2
    exit 1
fi

echo "==> git: bundle, tag commit, log, status"
COMMIT=""
if ! git -C "$REPO" rev-parse --git-dir >/dev/null 2>&1; then
    error "$REPO is not a git repository"
else
    if COMMIT=$(git -C "$REPO" rev-parse --verify --quiet "${TAG}^{commit}" 2>/dev/null) && [ -n "$COMMIT" ]; then
        rm -f "$DEST/repo/TAG_NOT_FOUND.txt"
    else
        error "tag '$TAG' does not resolve to a commit; recording HEAD instead"
        COMMIT=$(git -C "$REPO" rev-parse --verify HEAD 2>/dev/null || true)
        echo "tag '$TAG' not found at $(utc); tag-commit.txt holds HEAD ($COMMIT)" \
            > "$DEST/repo/TAG_NOT_FOUND.txt"
    fi
    printf '%s\n' "$COMMIT" > "$DEST/repo/tag-commit.txt"

    rm -f "$DEST/repo/skc.bundle"
    if git -C "$REPO" bundle create "$DEST/repo/skc.bundle" --all; then
        git -C "$REPO" bundle verify "$DEST/repo/skc.bundle" \
            > "$DEST/repo/bundle-verify.txt" 2>&1 || error "git bundle verify failed (see repo/bundle-verify.txt)"
    else
        error "git bundle create failed"
    fi

    git -C "$REPO" log -1 --format=fuller "$COMMIT" > "$DEST/repo/git-log-1.txt" 2>/dev/null || warn "git log -1 failed"
    git -C "$REPO" log --oneline --decorate "$COMMIT" > "$DEST/repo/git-log-oneline.txt" 2>/dev/null || warn "git log --oneline failed"
    git -C "$REPO" log --oneline --decorate --all > "$DEST/repo/git-log-oneline-all.txt" 2>/dev/null || true
    git -C "$REPO" status --porcelain=v1 --ignored > "$DEST/repo/git-status.txt" 2>/dev/null || warn "git status failed"
    git -C "$REPO" rev-parse HEAD > "$DEST/repo/HEAD-commit.txt" 2>/dev/null || true
    git -C "$REPO" show-ref > "$DEST/repo/refs.txt" 2>/dev/null || true
    git -C "$REPO" remote -v > "$DEST/repo/remotes.txt" 2>/dev/null || true
fi

echo "==> research assets (as of the tag; differing working-tree copies kept separately)"
rm -rf "$DEST/docs/working-tree"
DOC_COUNT=0
for f in "${DOC_FILES[@]}"; do
    in_tag=0
    if [ -n "$COMMIT" ] && git -C "$REPO" cat-file -e "$COMMIT:$f" 2>/dev/null; then
        if git -C "$REPO" cat-file blob "$COMMIT:$f" > "$DEST/docs/$f" 2>/dev/null; then
            in_tag=1
            DOC_COUNT=$((DOC_COUNT + 1))
        else
            rm -f "$DEST/docs/$f"
        fi
    fi
    if [ -f "$REPO/$f" ]; then
        if [ "$in_tag" -eq 0 ]; then
            cp -p "$REPO/$f" "$DEST/docs/$f" && DOC_COUNT=$((DOC_COUNT + 1))
            mkdir -p "$DEST/docs/working-tree"
            echo "$f: not in tag commit; copied from working tree" >> "$DEST/docs/working-tree/NOTES.txt"
        elif ! cmp -s "$REPO/$f" "$DEST/docs/$f"; then
            mkdir -p "$DEST/docs/working-tree"
            cp -p "$REPO/$f" "$DEST/docs/working-tree/$f"
            echo "$f: working tree differs from tag; working copy in docs/working-tree/" >> "$DEST/docs/working-tree/NOTES.txt"
        fi
    elif [ "$in_tag" -eq 0 ]; then
        warn "doc $f not found (tag or working tree)"
    fi
done

echo "==> run data (results.jsonl + trajectories + workspaces without target/)"
for d in "$RUNS"/*/; do
    d="${d%/}"
    name=$(basename "$d")
    if [ ! -f "$d/results.jsonl" ]; then
        warn "run '$name' has no results.jsonl; skipped"
        continue
    fi
    out="$DEST/data/$name"
    mkdir -p "$out"
    cp -p "$d/results.jsonl" "$out/results.jsonl" || error "copy of $name/results.jsonl failed"

    rm -rf "$out/trajectories"
    if [ -d "$d/trajectories" ]; then
        cp -rp "$d/trajectories" "$out/trajectories" || warn "copy of $name/trajectories incomplete"
    fi

    rm -f "$out/workspaces.tar.gz.partial"
    if [ -d "$d/workspaces" ]; then
        echo "    $name: packing workspaces (excluding target/)"
        tar -C "$d" --exclude='*/target' --exclude='target' -czf "$out/workspaces.tar.gz.partial" workspaces
        rc=$?
        if [ "$rc" -le 1 ] && [ -s "$out/workspaces.tar.gz.partial" ]; then
            mv -f "$out/workspaces.tar.gz.partial" "$out/workspaces.tar.gz"
            [ "$rc" -eq 1 ] && warn "$name: tar reported files changing while read"
        else
            rm -f "$out/workspaces.tar.gz.partial"
            warn "$name: workspaces tarball failed (tar rc=$rc)"
        fi
    else
        rm -f "$out/workspaces.tar.gz"
    fi
done

echo "==> analysis reports"
for f in "$RUNS"/screen_*.json "$RUNS"/screen_selected_*.txt "$RUNS"/turncap_report.json; do
    [ -f "$f" ] && cp -p "$f" "$DEST/analysis/"
done
if [ -f "$REPO/results/full_report.json" ]; then
    cp -p "$REPO/results/full_report.json" "$DEST/analysis/" || warn "copy of full_report.json failed"
fi

echo "==> environment"
VPY="$VENV/bin/python"
VPIP="$VENV/bin/pip"

ver() {
    local label="$1"; shift
    local out=""
    if have "$1"; then out=$(run_to 30 "$@" 2>&1 | head -n1) || true; fi
    printf '%-22s %s\n' "$label" "${out:-not available}"
}
pkgver() {
    local out=""
    if [ -x "$VPY" ]; then
        out=$(run_to 60 "$VPY" -c "import importlib.metadata as m; print(m.version('$1'))" 2>/dev/null) || true
    fi
    printf '%-22s %s\n' "$1 (venv)" "${out:-not available}"
}

{
    echo "host:                  $(hostname 2>/dev/null || cat /etc/hostname 2>/dev/null || echo unknown)"
    echo "captured (UTC):        $(utc)"
    echo "uname -a:              $(uname -a 2>/dev/null || echo n/a)"
    echo "os:                    $( (. /etc/os-release 2>/dev/null && echo "${PRETTY_NAME:-unknown}") || echo unknown)"
    echo
    echo "== toolchains =="
    ver "python3"   python3 --version
    if [ -x "$VPY" ]; then
        printf '%-22s %s\n' "python (venv)" "$("$VPY" --version 2>&1 | head -n1)"
    else
        printf '%-22s %s\n' "python (venv)" "not available ($VPY)"
    fi
    ver "node"      node --version
    ver "go"        go version
    ver "rustc"     rustc --version
    ver "cargo"     cargo --version
    ver "java"      java -version
    ver "gcc"       gcc --version
    echo
    echo "== ML stack (study venv: $VENV) =="
    pkgver vllm
    pkgver transformers
    pkgver torch
    torch_info=""
    if [ -x "$VPY" ]; then
        torch_info=$(run_to 120 "$VPY" -c 'import torch; print("torch", torch.__version__, "| cuda", torch.version.cuda, "| cudnn", torch.backends.cudnn.version(), "| cuda available", torch.cuda.is_available(), "| devices", torch.cuda.device_count())' 2>/dev/null) || true
    fi
    printf '%-22s %s\n' "torch CUDA" "${torch_info:-not available}"
    nvcc_info=""
    if have nvcc; then nvcc_info=$(nvcc --version 2>/dev/null | grep -i release | head -n1) || true; fi
    printf '%-22s %s\n' "nvcc" "${nvcc_info:-not available}"
    echo
    echo "== GPUs (nvidia-smi) =="
    if have nvidia-smi; then
        run_to 30 nvidia-smi --query-gpu=index,name,driver_version,memory.total --format=csv,noheader 2>/dev/null || echo "query failed"
        run_to 30 nvidia-smi 2>/dev/null | grep -o 'CUDA Version: *[0-9.]*' | head -n1 || true
    else
        echo "nvidia-smi not available"
    fi
} > "$DEST/env/versions.txt"

if [ -x "$VPIP" ]; then
    run_to 120 "$VPIP" freeze > "$DEST/env/pip-freeze.txt" 2>/dev/null || warn "pip freeze failed"
else
    echo "pip not found at $VPIP ($(utc))" > "$DEST/env/pip-freeze.txt"
    warn "study venv pip not found at $VPIP"
fi

if have nvidia-smi; then
    run_to 30 nvidia-smi > "$DEST/env/nvidia-smi.txt" 2>&1 || warn "nvidia-smi failed"
else
    echo "nvidia-smi not available ($(utc))" > "$DEST/env/nvidia-smi.txt"
fi

rm -rf "$DEST/env/models"
for m in "$MODELS"/*/; do
    m="${m%/}"
    if [ -f "$m/config.json" ]; then
        mkdir -p "$DEST/env/models/$(basename "$m")"
        cp -p "$m/config.json" "$DEST/env/models/$(basename "$m")/config.json" 2>/dev/null || warn "copy of $m/config.json failed"
    fi
done
[ -d "$DEST/env/models" ] || warn "no model config.json found under $MODELS"

for port in "${VLLM_PORTS[@]}"; do
    f="$DEST/env/vllm-models-$port.json"
    rm -f "$f" "$f.partial" "$DEST/env/vllm-models-$port.unreachable.txt"
    ok=0
    if have curl; then
        curl -fsS --max-time 10 "http://localhost:$port/v1/models" -o "$f.partial" 2>/dev/null && ok=1
    elif have python3; then
        python3 -c 'import sys,urllib.request; sys.stdout.write(urllib.request.urlopen(sys.argv[1], timeout=10).read().decode())' \
            "http://localhost:$port/v1/models" > "$f.partial" 2>/dev/null && ok=1
    fi
    if [ "$ok" -eq 1 ] && [ -s "$f.partial" ]; then
        mv -f "$f.partial" "$f"
    else
        rm -f "$f.partial"
        echo "no response from http://localhost:$port/v1/models at $(utc)" > "$DEST/env/vllm-models-$port.unreachable.txt"
        warn "vLLM port $port unreachable"
    fi
done

echo "==> provenance (presync snapshots, server-only configs)"
for p in "$ROOT"/presync-*/; do
    p="${p%/}"
    pname=$(basename "$p")
    rm -rf "$DEST/provenance/$pname"
    cp -rp "$p" "$DEST/provenance/$pname" 2>/dev/null || warn "copy of $pname incomplete"
done

SOC="$DEST/provenance/server-only-configs"
SMC="$DEST/provenance/server-modified-configs"
SOC_LIST="$DEST/provenance/server-only-configs.txt"
rm -rf "$SOC" "$SMC"
mkdir -p "$SOC"
: > "$SOC_LIST"

declare -A SEEN=()
consider_config() {
    local rel="$1"
    [ -n "${SEEN[$rel]+x}" ] && return 0
    SEEN[$rel]=1
    if [ ! -f "$REPO/$rel" ]; then
        echo "missing-on-host   $rel" >> "$SOC_LIST"
        return 0
    fi
    if [ -n "$COMMIT" ] && git -C "$REPO" cat-file -e "$COMMIT:$rel" 2>/dev/null; then
        if ! git -C "$REPO" cat-file blob "$COMMIT:$rel" 2>/dev/null | cmp -s - "$REPO/$rel"; then
            mkdir -p "$SMC/$(dirname "$rel")"
            cp -p "$REPO/$rel" "$SMC/$rel" 2>/dev/null || true
            echo "modified-vs-tag   $rel" >> "$SOC_LIST"
        fi
        return 0
    fi
    mkdir -p "$SOC/$(dirname "$rel")"
    if cp -p "$REPO/$rel" "$SOC/$rel" 2>/dev/null; then
        echo "server-only       $rel" >> "$SOC_LIST"
    else
        warn "copy of server-only config $rel failed"
    fi
}

if [ -d "$REPO/configs" ]; then
    while IFS= read -r -d '' cf; do
        consider_config "${cf#"$REPO"/}"
    done < <(find "$REPO/configs" -type f -print0 2>/dev/null | sort -z)
fi
for rel in "${KNOWN_SERVER_ONLY_CONFIGS[@]}"; do
    consider_config "$rel"
done
[ -s "$SOC_LIST" ] || echo "none: every file under configs/ matches the tag commit" > "$SOC_LIST"

echo "==> secrets scan"
SCAN="$DEST/SECRETS_SCAN.txt"
hits=$(
    {
        ( cd "$DEST" && grep -rIlE -e "$SECRET_RE" data docs env provenance analysis 2>/dev/null ) || true
        for d in "$RUNS"/*/; do
            d="${d%/}"
            name=$(basename "$d")
            [ -f "$d/results.jsonl" ] && [ -d "$d/workspaces" ] || continue
            grep -rIlE --exclude-dir=target -e "$SECRET_RE" "$d/workspaces" 2>/dev/null \
                | sed "s|^$d/|data/$name/workspaces.tar.gz:|" || true
        done
    } | sort -u
)
if [ -n "$hits" ]; then
    printf '%s\n' "$hits" > "$SCAN"
    error "credential-shaped strings found in $(printf '%s\n' "$hits" | wc -l) file(s); see SECRETS_SCAN.txt"
else
    echo "clean: no credential-shaped strings found" > "$SCAN"
fi

echo "==> README"
mains=("$DEST"/data/main_s*/results.jsonl)
RESULTS_ARGS=""
if [ "${#mains[@]}" -gt 0 ]; then
    for f in "${mains[@]}"; do
        run=$(basename "$(dirname "$f")")
        RESULTS_ARGS+="        --results \"\$A/data/$run/results.jsonl\" \\"$'\n'
    done
else
    RESULTS_ARGS+="        --results \"\$A/data/main_s0/results.jsonl\" \\"$'\n'
    RESULTS_ARGS+="        --results \"\$A/data/main_s1/results.jsonl\" \\"$'\n'
fi

SAMPLE_KEYS="(could not be read)"
first_results=""
for f in "$DEST"/data/*/results.jsonl; do first_results="$f"; break; done
if [ -n "$first_results" ] && have python3; then
    SAMPLE_KEYS=$(python3 -c 'import json,sys
with open(sys.argv[1]) as fh:
    r = json.loads(fh.readline())
print(", ".join(sorted(r)))' "$first_results" 2>/dev/null) || SAMPLE_KEYS="(could not be read)"
    SAMPLE_KEYS="$SAMPLE_KEYS   [from data/$(basename "$(dirname "$first_results")")]"
fi

cat > "$DEST/README.txt" <<EOT
skill-composition study — server-side archive
=============================================
tag:        $TAG
commit:     $COMMIT
created:    $(utc)  on $(hostname 2>/dev/null || echo unknown)

What this is
------------
A self-contained copy of everything needed to audit or rebuild the study:
the complete git history, the research documents, every rollout record with
the full agent trajectories, the per-rollout workspaces (task state and grader
output, i.e. the evidence behind each success), the software/GPU environment
the runs used, and server-side provenance that never reached git. It is meant
to survive the loss of this working directory and of the GitHub remote.

Workspaces
----------
data/<run>/workspaces.tar.gz holds that run's workspaces/ directory with ONLY
cargo build trees removed (tar --exclude='*/target' --exclude='target'). Those
build trees were ~2.1 GB of the 2.3 GB of run data and are pure compiler output;
everything else (task files, agent edits, grader logs) is kept. Unpack with:
    tar -xzf data/<run>/workspaces.tar.gz -C /some/dir

Restore the code
----------------
From the archive root:
    git clone repo/skc.bundle
    git -C skc checkout \$(cat repo/tag-commit.txt)

Reproduce the headline number from the archived results.jsonl files
-------------------------------------------------------------------
From the archive root, after restoring the code as above:
    A="\$PWD"
    cd skc && PYTHONPATH=src python -m skcompose.analysis.report \\
${RESULTS_ARGS}        --factors prove,root,subtract,tester \\
        --tasks results/test_tasks.txt --cells 16 --seeds 3

Expect: pooled +1.17 pp, se 0.72, 90 % CI [-0.07, +2.40], TOST EQUIVALENT.
The Python environment that produced it is pinned in env/pip-freeze.txt.

Layout
------
  README.txt                    this file
  MANIFEST.txt                  tag/commit, per-run row counts, sizes, sha256 of every file
  SECRETS_SCAN.txt              credential-shaped-string scan result
  repo/skc.bundle               complete git history (git bundle --all)
  repo/tag-commit.txt           the frozen commit
  repo/git-log-1.txt            git log -1 of that commit
  repo/git-log-oneline.txt      full history to that commit, one line each
  repo/git-status.txt           git status --porcelain=v1 --ignored at archive time
  docs/                         $DOC_COUNT research assets at the tag (incl. PREREGISTRATION.md
                                and PREREG_POSTHOC.md); docs/working-tree/ = uncommitted variants
  data/<run>/results.jsonl      one JSON object per rollout
  data/<run>/trajectories/      full turn-by-turn transcripts
  data/<run>/workspaces.tar.gz  per-rollout workspaces without target/ build trees
  analysis/                     screening reports/selections, turncap report, full_report.json
  env/versions.txt              host, OS, kernel, toolchains, vllm/transformers/torch, CUDA, GPUs
  env/pip-freeze.txt            study venv ($VENV)
  env/nvidia-smi.txt            full nvidia-smi output
  env/models/<model>/config.json  served model configs
  env/vllm-models-<port>.json   vLLM /v1/models response (ports ${VLLM_PORTS[*]})
  provenance/presync-*/         pre-sync snapshots of the server tree
  provenance/server-only-configs/  configs present on the host but not in git at the tag
  provenance/server-only-configs.txt  list (also notes configs modified vs the tag)

Per-rollout record (one line of results.jsonl)
----------------------------------------------
Each line is one JSON object describing one rollout: task, condition, seed,
success, turns, token counts, the behavioural probes, the stop reason,
n_truncated, the control layer actually injected, and the exact sampler
parameters. The matching transcript (every bash command and observation) is in
trajectories/, and the final task state plus grader output is in the
workspaces tarball.
Keys present in the first archived record:
  $SAMPLE_KEYS

Integrity
---------
    sha256sum -c <(sed -n '/^== sha256 ==\$/,\$p' MANIFEST.txt | tail -n +2)
EOT

echo "==> manifest"
{
    echo "skill-composition study archive"
    echo "tag:            $TAG"
    echo "tag commit:     $COMMIT"
    echo "created (UTC):  $(utc)"
    echo "host:           $(hostname 2>/dev/null || echo unknown)"
    echo "secrets scan:   $(head -n1 "$SCAN" 2>/dev/null)"
    echo
    echo "== rollouts per run =="
    printf '%-28s %8s %12s %s\n' "run" "rows" "traj_files" "workspaces.tar.gz"
    total=0
    for d in "$DEST"/data/*/; do
        d="${d%/}"
        [ -f "$d/results.jsonl" ] || continue
        n=$(wc -l < "$d/results.jsonl")
        n=$((n + 0))
        t=0
        [ -d "$d/trajectories" ] && t=$(find "$d/trajectories" -type f | wc -l)
        w="absent"
        [ -f "$d/workspaces.tar.gz" ] && w=$(du -h "$d/workspaces.tar.gz" | cut -f1)
        printf '%-28s %8d %12d %s\n' "$(basename "$d")" "$n" "$t" "$w"
        total=$((total + n))
    done
    printf '%-28s %8d\n' "TOTAL" "$total"
    echo
    echo "== counts =="
    echo "trajectory files:    $(find "$DEST/data" -path '*/trajectories/*' -type f | wc -l)"
    echo "workspace archives:  $(find "$DEST/data" -name workspaces.tar.gz -type f | wc -l)"
    echo "total size:          $(du -sh "$DEST" | cut -f1)"
    echo
    echo "== sha256 =="
    ( cd "$DEST" && find . -type f ! -path ./MANIFEST.txt -print0 | sort -z | xargs -0 -r sha256sum )
} > "$DEST/MANIFEST.txt"

echo "==> sizes"
du -sh "$DEST"
du -sh "$DEST"/*
echo "==> warnings: $WARNINGS   errors: $ERRORS"
echo "==> done: $DEST"
if [ "$ERRORS" -gt 0 ]; then
    exit 1
fi
exit 0
