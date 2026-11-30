# Tree-spec `tau` diagnostics

Observational tooling for the dynamic-verification tree speculator
(`tree_spec_config.tau`). Everything here is side-effect free for the engine
under test: the hooks copy buffers to the host and never change control flow.

## Layout

| File | Role |
| --- | --- |
| `sitecustomize.py` | Import-hook frame (put on `PYTHONPATH`). Loads `dv_timing` when `DV_TIMING=1` and `dv_dump` when `DV_DUMP=<prefix>`. Also carries two compatibility shims for a core build without `prefill_context_kv_only` / MegaTree-width `SpecDecodingStats`. |
| `dv_timing.py` | CPU-side step spans (target `execute_model` -> `sample_tokens`), bucketed by `<cg_mode>:<num_tokens>`; prints `[dv-timing]` means every `DV_TIMING_EVERY` steps. |
| `dv_dump.py` | Appends one JSON line per request row per step with the best-first tree buffers and the acceptance of that step. Default (`DV_DUMP_NOOP_PRUNE=1`) neutralises `apply_confidence_prune` so the run follows the un-pruned baseline trajectory while `tau > 0` still publishes `node_scores`. `DV_DUMP_NOOP_PRUNE=0` observes the real pruned run. `DV_DUMP_FULL_WIDTH=1` advertises no gear width (full 65-row graph) for a "full-width tau" reference. |
| `run_case_v2.py` | Serial case runner (8 requests, summary.json with `throughput_tps`, `mean_tpot_ms`, `spec.acceptance_length`, `spec.num_drafts`, per-request `request-i.json`). Honours `launch.json.profile_warmup` (torch profiler on the warmup request only). |
| `run_case_compat.py` | Entry point used by the launcher; applies the shims then runs `run_case.py`. |
| `dv_setup_case_v2.py` | Creates a fresh case directory from a template `launch.json` (policy `baseline | tau010 | tau015 | tau020 | tau025 | dump`, devices `2,7 | 4,5`, selection file, frozen source manifest). |
| `cmp_cases.py` | Request-by-request comparison of two cases (token ids, text, acceptance, drafts) -> `BITWISE_EQ` / `DIVERGED`. |
| `launch_pair.ps1` | Generates the bash script that (re)creates and launches up to two cases on the two device pairs, with a leftover-process guard. |
| `offline_prune_analysis.py` | Counterfactual comparison of the node policy (keep nodes with cumulative log-prob >= log(tau)) against the former per-layer policy on dumped baseline trees; reports verification rows, admitted depth and first-order emitted tokens per step for a list of `--taus` / `--gears`. |
| `offline_prune_extra.py` | Splits the extra pruning of the node policy into "good" (baseline-rejected nodes) and "bad" (nodes on the real accepted path); recall of accepted nodes and tokens per verification row. |
| `fork_diff.py` | Explains where a narrow tau run diverges from the full-tree dump run (`OVER_PRUNE` / `TREE_DIFF` / `VERIFY_DIFF`) and validates the offline model against the real pruned run before the fork. |

## Usage (inside the container, device pair `2,7` or `4,5`)

```bash
# 1. case from the frozen template
python3 dv_setup_case_v2.py perf-prose-tau020 tau020 0.2 2,7 selection.json source-dv-a6

# 2a. performance run
cd cases/perf-prose-tau020 && setsid nohup python3 run_case_compat.py > run.out 2>&1 < /dev/null &

# 2b. full-tree dump run (offline analysis input; tau tiny so node_scores are published)
cd cases/dump-full-prose && DV_DUMP=$PWD/dump setsid nohup python3 run_case_compat.py > run.out 2>&1 < /dev/null &

# 2c. CPU-side timing spans
cd cases/timing && DV_TIMING=1 setsid nohup python3 run_case_compat.py > run.out 2>&1 < /dev/null &
```

The launcher puts `diagnostics/` on `PYTHONPATH` so `sitecustomize.py` is picked up;
`run_case_v2.py` reads `diagnostics/runtime-environment.json` for the environment
overrides of the frozen environment.

## Offline analysis (host)

```bash
python offline_prune_analysis.py --out all prose=dump-full-prose/dump.*.jsonl classical=dump-full-classical/dump.*.jsonl noise=dump-full-noise/dump.*.jsonl
python offline_prune_extra.py prose=dump-full-prose/dump.*.jsonl classical=... noise=...
python fork_diff.py dump-full-prose/dump.<pid>.jsonl dump-narrow-prose/dump.<pid>.jsonl --tau 0.2 --json fork.json
```

Reports: `all/REPORT.md` (full tau table + histograms), `all/steps.csv`, `all/summary.json`.