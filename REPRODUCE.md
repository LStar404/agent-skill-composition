# Reproducing this study

Everything below was run on `ssh jiajian@10.147.20.54` (Ubuntu, 2 × RTX 3090 24 GB, driver 550.120) except the analysis, which runs anywhere with Python ≥ 3.10. The commands are the ones actually used, not an idealised version.

## 0. What is pinned

| Item | Value |
|---|---|
| Model | `Qwen/Qwen3-14B-AWQ` (ModelScope), 9.4 GB, 2 shards |
| Server | vLLM 0.10.1, torch 2.7.1+cu126, transformers 4.55.4, `--max-model-len 24576 --gpu-memory-utilization 0.92 --enable-prefix-caching` |
| Two replicas | one per GPU: ports 8000 and 8001, identical flags |
| Sampler | temperature 0.7, top_p 0.8, top_k 20, min_p 0.0, thinking **off**, per-cell seed `sha256(task\|condition\|seed) mod (2^31−1)` |
| Caps | `max_turns` 16, `max_completion_tokens` 2048, `max_observation_chars` 2000, `token_cap` 200000 |
| Task pool | polyglot Python (Aider `polyglot-benchmark`), 33 valid of 34, `paasio` excluded |
| Split | 8 dev (the pilot-touched tasks) / 25 test, test sha256 `e4b3706a…` |
| Freeze | preregistration commit `c5580eb`, UTC 2026-12-07T17:52:35Z |

**Transformers must be pinned.** An unpinned install pulls transformers 5.x and both vLLM 0.8.5 and 0.10.1 crash in `get_cached_tokenizer` with `AttributeError: Qwen2Tokenizer has no attribute all_special_tokens_extended`.

**HuggingFace is blocked from the host**, so every download goes through ModelScope (`modelscope download --model … --local_dir …`).

## 1. Environment

```bash
cd ~/research
python3 -m virtualenv .venv10                      # python3.10-venv is NOT installed; virtualenv works without sudo
.venv10/bin/pip install -U pip
.venv10/bin/pip install "vllm==0.10.1" modelscope  # pulls torch 2.7.1+cu126
.venv10/bin/pip install "transformers==4.55.4" "huggingface_hub==0.34.4"
.venv10/bin/pip install pytest pyyaml scipy        # scipy is needed by the analysis
```

`torch 2.7.1+cu126` does run on the driver-550 host (`torch.cuda.is_available() == True`), so the newer vLLM is usable in principle; the blocker earlier was Qwen3-MoE *quantised* support, not CUDA.

## 2. Model and data

```bash
.venv10/bin/modelscope download --model Qwen/Qwen3-14B-AWQ --local_dir ~/research/models/q3-14b-awq
git clone https://github.com/LStar404/agent-skill-composition.git ~/research/skc
git clone --depth 1 https://github.com/Aider-AI/polyglot-benchmark.git ~/research/polyglot
mkdir -p ~/research/skc/data/external && ln -sfn ~/research/polyglot ~/research/skc/data/external/polyglot-benchmark
```

## 3. Serve two replicas

```bash
cd ~/research
for i in 0 1; do
  port=$((8000+i))
  nohup setsid bash -c "exec env CUDA_VISIBLE_DEVICES=$i ~/research/.venv10/bin/python -m vllm.entrypoints.openai.api_server \
    --model ~/research/models/q3-14b-awq --served-model-name q3-14b-awq \
    --max-model-len 24576 --gpu-memory-utilization 0.92 --enable-prefix-caching --port $port \
    > /tmp/vllm14b_$i.log 2>&1" </dev/null >/dev/null 2>&1 &
  echo $! > /tmp/vllm14b_$i.pid
done
curl -s http://127.0.0.1:8000/v1/models && curl -s http://127.0.0.1:8001/v1/models
```

**Do not use `pkill -f vllm.entrypoints`** from an ssh command line that also contains that string: `pkill -f` matches the ssh session's own command line and kills the session before the launch runs. Use the PID files.

## 4. Verify the verifiers before any model run

```bash
cd ~/research/skc
PYTHONPATH=src .venv10/bin/python -c "
from skcompose import tasks
ts = tasks.load_polyglot('data/external/polyglot-benchmark', lang='python')
print(tasks.selfcheck(ts, '/tmp/selfcheck', timeout=90))"
```

A task whose gold solution fails its own tests, or whose pristine stub passes, cannot measure anything. Expected: 33 of 34 valid (`paasio` excluded — its test imports a helper module outside the task file set).

## 5. The runs

```bash
cd ~/research/skc
# instrument gate (dev only): 8 dev tasks x 3 seeds
PYTHONPATH=src nohup setsid .venv10/bin/python -m skcompose.runner \
  --config configs/gate_14b.yaml --run-dir ~/research/runs/gate14b_d3 --run-id gate14bD3 --workers 3 > /tmp/gate.log 2>&1 &

# main confirmatory run, one shard per replica (each shard has its own run dir: ONE writer per directory)
PYTHONPATH=src nohup setsid .venv10/bin/python -m skcompose.runner \
  --config configs/main_factorial_s0.yaml --run-dir ~/research/runs/main_s0 --run-id mains0 --workers 3 > /tmp/main_s0.log 2>&1 &
PYTHONPATH=src nohup setsid .venv10/bin/python -m skcompose.runner \
  --config configs/main_factorial_s1.yaml --run-dir ~/research/runs/main_s1 --run-id mains1 --workers 3 > /tmp/main_s1.log 2>&1 &

# exploratory arms, run after the main run frees the replicas
PYTHONPATH=src nohup setsid .venv10/bin/python -m skcompose.runner \
  --config configs/ablation_s0.yaml --run-dir ~/research/runs/abl_gen_s0 --run-id ablgen0 --layer generic --workers 3 > /tmp/abl_gen0.log 2>&1 &
```

Every run is resumable: results are appended to JSONL with `fsync`, a run directory is guarded by an exclusive `.lock`, and a truncated final line is tolerated. Re-launching the same command resumes. **Never start two runners on one run directory** — that produced 47 rows where 32 were expected (see FAILURES.md F5).

## 6. Analysis

```bash
cd ~/research/skc
PYTHONPATH=src .venv10/bin/python -m skcompose.analysis.report \
  --results ~/research/runs/main_s0/results.jsonl \
  --results ~/research/runs/main_s1/results.jsonl \
  --factors prove,root,subtract,tester \
  --tasks data/test_tasks.txt --cells 16 --seeds 3 --margin 0.05 \
  --json-out ~/research/runs/main_report.json
```

The driver **refuses to analyse an incomplete grid** (it names the first missing or duplicate `(task_id, condition, seed)` keys and exits 2) before it estimates anything. It prints the primary confirmatory contrast, the D6 secondary contrast on non-degenerate tasks, the floor/ceiling counts, the per-skill exploratory table, and a generated "what this supports / what it does not" paragraph.

## 7. Checks that were worth their cost

- `python -m pytest -q` — 98 tests, including exact recovery of a planted +10 pp effect by the factorial estimator and the refusal paths.
- `tests/test_runner_e2e.py` — proves resume and tolerance of a truncated results file without a GPU.
- `tests/test_protocol_guard.py` — proves a no-op submit is rejected exactly once and that the preamble contains no strategy advice (strategy is the treatment; it must not leak into the control arm).

## 8. Known environment traps (all cost real time)

1. Transformers 5.x breaks vLLM's tokenizer; pin 4.55.4 for vLLM 0.10.1.
2. `pkill -f <pattern>` inside an ssh command can match the ssh command itself.
3. A `nohup … &` launch inside an ssh command that dies with the link **does not run at all**; verify by checking that the log file was truncated/created.
4. The ZeroTier link to the host drops for minutes; every long job must be detached with a log file and a PID file.
5. At 32 k context the 8B model allows only 1.29× concurrency on one 3090, so concurrent long-context rollouts preempt-continuously and throughput collapses; 24 k with the 14B-AWQ gives 2.93×.
6. vLLM can deadlock with requests "running" and `0.0 tok/s` at low KV usage; only a restart clears it. Check `vllm:num_requests_running` and the throughput line before assuming slowness.

## Status of the local instrument (2026-12-09)

The local Qwen3-14B-AWQ weights and the two vLLM replicas on ports 8000/8001 have been **removed from the server at the operator's request**: the model directories (`q3-14b-awq`, `q3-1.7b`, `q3-30b-gptq`, `q3-8b`, about 45 GB) are deleted and both engines are stopped. The Python environment, the code, all run directories and every archived rollout are kept.

This does not affect any result in the paper: every local number was produced and archived before the removal, and the archived rollouts carry the model name, sampler, seed, stop reason and pass counts. It does affect **re-running** the local arms. To do that, re-download the weights (they came from the `hf-mirror.com` mirror, since `huggingface.co` is not reachable from this host), start vLLM with `--max-model-len 24576 --gpu-memory-utilization 0.92 --enable-prefix-caching` on ports 8000 and 8001, and re-run the configs in `configs/`. The exact serving stack was vLLM 0.10.1 with transformers 4.55.4.

The hosted arms are unaffected and remain re-runnable: StepFun (`step_plan/v1`) and the OpenCode Go gateway.
