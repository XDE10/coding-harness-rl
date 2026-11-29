# V5 reproduction and evidence

## Run the published seed2 configuration

```bash
HARNESS=pi STEPS=50 LOSS_MODE=tis_clip LORA_SEED=2027 ROLLOUT_SEED=102 \
  OUT_DIR=./runs/v5_pi_seed2 bash scripts/run_train.sh
```

`LORA_SEED` controls LoRA initialization. `ROLLOUT_SEED` controls task ordering, minibatch ordering and the per-call sampling seeds. The command reproduces the recorded V5 seed2 settings. The original run did not publish a complete dependency lock or content hashes, so the pinned rebuild is a starting point for a fresh reproduction. Early cutoff also makes admitted groups depend on wall-clock completion order.

Use [the GPU setup script](../scripts/setup_gpu.sh) on Linux with the GPU memory and Node.js needed by the protocol. A working bubblewrap is required. Running as root also requires a dedicated unprivileged `agent` account. For a custom GPU stack, set `GPU_CONSTRAINTS` to a local pip constraints file. Setup records the resolved Python packages at `$OCA_HOME/gpu-constraints.txt`. Model, SWE-smith data and mirrors, the Verified dataset and the default published LoRA have explicit revisions in the [protocol files](../protocol) and [setup scripts](../scripts). The model and dataset revisions were captured for this rebuild.

Each training run records the effective protocol, the two seeds, the ordered tasks and their content hashes, code hash, CLI and library versions, and GPU/driver information in `run_manifest.json`. The CLI checks the complete frozen list before starting the engine. A missing SWE-smith task or grader causes the frozen build to fail. Train from a complete checkpoint in the same output directory with the same configuration. A checkpoint is resumable when `COMPLETE.json` and its matching train state exist. The trainer retains all per-step adapters and the optimizer/RNG state for the latest completed step. For a historical adapter, use `--init-lora` with a fresh output directory.

## What the historical V5 results measure

- The **11,220** rows count arm × task × generation-seed trials. Pi, OpenCode and mini-swe-agent share the 65 heldout tasks. The two lightweight SWE suites share the 60 Verified-subset tasks. Recorded zero infrastructure errors uses the reports' error counter.
- The fixed Pi Soup scores **44.27%** versus **33.12%** Base across the five equally weighted suites. All five point estimates are positive. Seed2 has the highest observed mean at **45.22%**. The Soup recommendation reflects the observed trade-off across suites and is subject to adapter-selection bias. A confirmatory run should freeze the arm, endpoints and significance family before evaluating on fresh tasks.
- The recommended Soup's within-suite Holm p-values are **0.0242** (Pi heldout), **0.0968** (OpenCode heldout), **0.2709** (mini-swe-agent), **0.0056** (SWE-Pi), and **1.0000** (SWE-OpenCode). For seed2 on mini-swe-agent the adjusted p is **0.0198**, with a **+12.31 pp** point estimate. The historical archive lacks the complete per-task paired outcome matrix needed to estimate a joint interval from the released reports.
- The historical SWE scores used the lightweight grader and truncated pytest regressions. In the six-task spot-check there were **23 actual official executions**, with **20/23** matching the lightweight verdict and **16/19** lightweight passes confirmed. The broader **31/34** includes **11 empty-patch local failures**. Two exports were excluded from both counts. Three discordant passes were from the same Requests task. This provides evidence for the specific checked patches.
- The historical GSPO arm calculated ratios per packing segment, and logged a training-stage endpoint increase from 180 s to 1,177 s, about **6.5×**, as segment count rose from 29 to 238. The current implementation pools the token sums across the complete trajectory and uses one ratio, clip decision, and trajectory weight. A fixed-token replay can isolate packing overhead, followed by a controlled rerun to assess the template hypothesis and algorithm performance.
- Near-zero weight cosine occurred within Pi when both LoRA initialization and rollout seeds changed. Isolating either seed requires a controlled cross. Activation cosine used 16 prompts, and the weight-merge comparison describes the tested rank and mix weights. The data do not identify a denoising or DeltaNet mechanism.
- The **~40 GiB** figure is the training-phase reserved peak in the historical measurements. The report also records a rollout observation of **~91 GiB** for the 96 GB setup. The **0.11 s** figure refers to LoRA load/unload, and the **12–13.5×** figure is the ratio of raw turns to packed segments. Throughput and minimum memory for another hardware setup require a measured comparison.

## Fresh paired evaluation

The evaluation writes a run manifest, fingerprinted trial records, `eval_report.json`, a trajectory audit and, for SWE, one predictions file per arm and seed. `--skip-base` requires matching records for every task and seed. The local Verified grader now requests all listed pytest regressions within its venv runner. It uses the official Docker grade as a separate acceptance criterion. Start a free local vLLM port when an already-running engine cannot be verified against the requested model and configuration.

To estimate the equally weighted gain for a predeclared adapter across fresh suites, use the reports that include per-task deltas. The command resamples the tasks shared across harnesses together within each split.

```bash
python -m oca.compare_suites --arm soup_v5_pi_qr_svd \
  runs/eval_heldout_pi/eval_report.json runs/eval_heldout_opencode/eval_report.json \
  runs/eval_heldout_mini_swe/eval_report.json runs/eval_swe_verified_pi/eval_report.json \
  runs/eval_swe_verified_opencode/eval_report.json
```

For official rescoring, use the same 60 IDs and each exported predictions file with a pinned installation of the [official SWE-bench evaluation harness](https://github.com/SWE-bench/SWE-bench/blob/main/swebench/harness/run_evaluation.py). Use an isolated Docker host and a new run ID for each arm, seed and predictions revision.

```bash
mapfile -t ids < <(python -c 'import json; print(*json.load(open("protocol/swe_verified_60.json"))["instance_ids"], sep="\n")')
timeout 14400 python -m swebench.harness.run_evaluation \
  --dataset_name SWE-bench/SWE-bench_Verified --split test \
  --instance_ids "${ids[@]}" --predictions_path "$PREDICTIONS_FILE" \
  --max_workers 4 --run_id "$RUN_ID"
```

Report the complete 60-task denominator for every arm and seed. Keep the export counts for empty, oversized, inapplicable, other export errors and rollout errors next to the official Docker outcomes. The fresh official 60-task scores, independently held-out acceptance and causal retraining are pending.

## Evidence files

- [Historical per-suite reports and trajectory summaries](https://huggingface.co/XDE10/Qwen3.5-9B-Harness-Adapters-v5/tree/e986f449fc8e6545efa87b1ddfb0e4a30851d49e/results) and [published LoRAs](https://huggingface.co/XDE10/Qwen3.5-9B-Harness-Adapters-v5/tree/e986f449fc8e6545efa87b1ddfb0e4a30851d49e/adapters).
- [Historical seven-run, per-step training telemetry](evidence/v5-training-curves.json). The available telemetry does not include a complete seed2 curve.
- [Historical 36-row Docker cross-check matrix](evidence/v5-docker-spotcheck.json). Each row joins the local rerun arm, task and seed with its official outcome or exclusion category.
