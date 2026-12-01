# V5 reproduction and evidence

## Run the published seed2 configuration

```bash
OCA_ALLOW_LEGACY_GRADING=1 HARNESS=pi STEPS=50 LOSS_MODE=tis_clip LORA_SEED=2027 ROLLOUT_SEED=102 \
  OUT_DIR=./runs/v5_pi_seed2 bash scripts/run_train.sh
```

`LORA_SEED` controls LoRA initialization. `ROLLOUT_SEED` controls task ordering, minibatch ordering and the per-call sampling seeds. The command reproduces the recorded V5 seed2 settings. The original run did not publish a complete dependency lock or content hashes, so the pinned rebuild is a starting point for a fresh reproduction. Early cutoff also makes admitted groups depend on wall-clock completion order.

Use [the GPU setup script](../scripts/setup_gpu.sh) on Linux with the GPU memory and Node.js needed by the protocol. A working bubblewrap is required. Run setup from a dedicated unprivileged account; the script refuses root execution before installing registry packages. For a custom GPU stack, set `GPU_CONSTRAINTS` to a local pip constraints file. Setup records the resolved Python packages at `$OCA_HOME/gpu-constraints.txt`. Model, SWE-smith data and mirrors, the Verified dataset and the default published LoRA have explicit revisions in the [protocol files](../protocol) and [setup scripts](../scripts). The model and dataset revisions were captured for this rebuild.

Each training run records the effective protocol, the two seeds, the ordered tasks and their content hashes, code hash, CLI and library versions, and GPU/driver information in `run_manifest.json`. The CLI checks the complete frozen list before starting the engine. A missing SWE-smith task or grader causes the frozen build to fail. Train from a complete checkpoint in the same output directory with the same configuration. A checkpoint is resumable when `COMPLETE.json` and its matching train state exist. The trainer retains all per-step adapters and the optimizer/RNG state for the latest completed step. For a historical adapter, use `--init-lora` with a fresh output directory.

## Local paths and adapter merging

Run the shell scripts from the checkout. `OCA_HOME` defaults to `~/.cache/oca`. Set it explicitly to reuse a cache in another location, such as `OCA_HOME=/content` for an older Colab cache. Set `OCA_MODEL_PATH` for a local model snapshot and `OCA_RUNS_DIR` to change the output root. When using a built wheel from outside the checkout, point `OCA_PROJECT_ROOT` to the checkout for benchmark input files.

After completing the default Pi run and seed2, merge them in an environment with `torch` and `safetensors` installed. The arguments take a name, local adapter path and weight.

```bash
python -m oca.merge --method qr_svd \
  --adapter pi_s1=./runs/v5_pi_tis_clip_s2026_r42/checkpoints/step_050:0.5 \
  --adapter pi_s2=./runs/v5_pi_seed2/checkpoints/step_050:0.5 \
  --out-dir ./runs/soup_v5_pi_qr_svd
```

For the cross-harness Super Adapter, supply one Pi checkpoint and one OpenCode checkpoint with `--method concat_2r`. For paired evaluation of any local adapter, set `LORA_SPEC="label=/path/to/adapter"` and a fresh `OUT_DIR` before running `scripts/run_eval.sh`.

## What the historical V5 results measure

- The **11,220** rows count arm × task × generation-seed trials. Pi, OpenCode and mini-swe-agent share the 65 heldout tasks. The two lightweight SWE suites share the 60 Verified-subset tasks. Recorded zero infrastructure errors uses the reports' error counter.
- The fixed Pi Soup scores **44.27%** versus **33.12%** Base across the five equally weighted suites. All five point estimates are positive. Seed2 has the highest observed mean at **45.22%**. The Soup recommendation reflects the observed trade-off across suites and is subject to adapter-selection bias. A confirmatory run should freeze the arm, endpoints and significance family before evaluating on fresh tasks.
- The recommended Soup's within-suite Holm p-values are **0.0242** (Pi heldout), **0.0968** (OpenCode heldout), **0.2709** (mini-swe-agent), **0.0056** (SWE-Pi), and **1.0000** (SWE-OpenCode). Under a post-hoc global 56-test Holm sensitivity adjustment across all five suites and candidate arms, Soup's adjusted p-values are **0.1012 / 0.4455 / 0.9287 / 0.0357 / 1.0000** (only SWE-Pi `< 0.05`). For seed2 on mini-swe-agent the within-suite adjusted p is **0.0198**, with a **+12.31 pp** point estimate. The historical archive lacks the complete per-task paired outcome matrix needed to estimate a joint interval from the released reports.
- Explicit `<think>` tag leakage (`think_tag_turn_rate`) is **0.0%** across all 11,220 audited trials, while the separate heuristic CoT-preamble regex (`reasoning_leak_trial_rate`, firing on prose such as `"let me think"` / `"step 1:"`) is **53.46%** for Soup on Pi heldout; public cleanliness claims apply strictly to explicit `<think>` tags. Trajectory audit schema v2 removes the unused per-turn `request_messages` branch and renames `error_recovery_rate` to descriptive `observed_error_marker_pass_rate` (`oc_heldout` Soup gained 22/26 net passes in trials without an observed error marker).
- The historical SWE scores used the lightweight grader with capped pytest regressions (`p2p[:25]`). Current code uses `swe_verified_full_p2p_v2` (all listed regressions, unified `90s` wall/CPU budgets, 3-tier SWE-Verified test-asset protection isolated from `swe_smith` training, and clean-base local grading of the exact exported `model_patch`). In the six-task spot-check there were **23 actual official executions**, with **20/23** matching the lightweight verdict and **16/19** lightweight passes confirmed. The broader **31/34** includes **11 empty-patch local failures**. Two exports were excluded from both counts. Three discordant passes were from the same Requests task. This provides evidence for the specific checked patches.
- The historical GSPO arm calculated ratios per packing segment, and logged a training-stage endpoint increase from 180 s to 1,177 s, about **6.5×**, as segment count rose from 29 to 238. The current implementation enforces two-stage GSPO validity gating (Stage-1 pre-advantage trainability check + Stage-2 post-`hf_old_lp` per-token engine-mismatch group gate) and pools token sums across the complete trajectory. Historical `protocol/oca-v5.json` leaves `max_context_tokens=32768` alongside the default `max_train_tokens=28672` (now explicitly logged via `over_training_context_turns` and `context_budgets`; hard alignment is deferred to V5.1). A fixed-token replay can isolate packing overhead, followed by a controlled rerun to assess the template hypothesis and algorithm performance.
- Near-zero weight cosine occurred within Pi when both LoRA initialization and rollout seeds changed (`mean_raw_A_cos = 0.0002` vs `0.99945` for same-init-seed RL pairs). Isolating either seed requires a controlled cross. Activation cosine used 16 prompts via an offline script not bundled in the main CLI (`oca/merge.py --analyze-activations-from` uses prefix-bounded trial slices), and the weight-merge comparison describes the tested rank and mix weights. The data do not identify a denoising or DeltaNet mechanism.
- The **~40 GiB** figure is the training-phase reserved peak in the historical measurements. The report also records a rollout observation of **~91 GiB** for the 96 GB setup. The **0.11 s** figure refers to LoRA load/unload, and the **12–13.5×** figure is the ratio of raw turns to packed segments. Training telemetry records `<6` admitted groups on `25/50` steps in `v5_pi_drgrpo_tis` (`10` total cancelled groups) and `26/50` in `v5_pi_turn_credit`, alongside rising late-stage zero-variance drops (`3.6 → 5.5/step`). Throughput and minimum memory for another hardware setup require a measured comparison.

## Fresh paired evaluation

Repository and SWE grading default to isolated suites. A task with no `tests_isolated` suite stops before rollout. Use `OCA_ALLOW_LEGACY_GRADING=1` when reproducing V5 with trusted submissions and the historical test suites. This mode runs the unmigrated pytest and Django suites with the submission in the same interpreter. Set a fresh output directory when changing grading modes. The run manifest records the selected mode and suite fingerprints.

To migrate a suite, place trusted pytest tests under `<grader_dir>/tests_isolated/`. Use `submission.call("package.module", "callable", *args, **kwargs)` from the `submission` fixture. Each call starts a fresh, network-isolated Linux bubblewrap worker and returns either `{"value": ...}` or `{"raises": "ExceptionName"}`. The controller owns the expected results and pytest assertions. Fixture setup and parametrization remain available on the controller. For richer objects or a stateful sequence within a test, an optional `<grader_dir>/submission_adapter.py` may expose a generic operation through `submission.call("oca_submission_adapter", "operation", ...)`. The adapter is visible to the worker. Keep expected results, test cases, and scoring decisions in the trusted suite.

For SWE tasks, the isolated worker receives the same candidate patch applied to the clean checkout. Port the behavior checked by the official test patch to external assertions. Tests that import the candidate Django application directly or monkeypatch its live objects require an adapter or a change in test design. Under `isolated-json-pytest-v2`, the trusted controller requires a complete result for every collected test. Deselection and incomplete or duplicate results invalidate the grade. Skipped cases cannot contribute to a pass. Validate failing and passing controls before comparing with historical grades.

The evaluation requires positive concurrency and keeps output outside an external base directory. It writes a run manifest, fingerprinted trial records, `eval_report.json`, a trajectory audit and, for SWE, one predictions file per arm and seed. If any expected trial is missing or has an infrastructure error, evaluation exits nonzero and writes diagnostics to `eval_report_incomplete.json` without confidence intervals or p-values. A legacy single-file source at the old 16,000-character limit is treated as potentially truncated on regrade.

Key evaluation invariants enforced in code:
- **Engine isolation**: `eval.py` always disables `VLLM_SERVER_DEV_MODE` / `--enable-sleep-mode` (stripping inherited env vars), binds `role: "eval"`, `enable_lora`, and static alias weight digests in `engine_identity`, verifies `/v1/models` advertises all configured static aliases on cold start, defaults to static `--lora-modules` (runtime LoRA hot-swap requires explicit `--allow-runtime-lora` AND active netns isolation), and never sends `/wake_up` when reusing an eval server.
- **Directory & cache integrity**: `eval.py` persists `run_manifest.json` before the first trial, rejects non-empty output directories missing `run_manifest.json`, and fails closed if `out_dir/run_manifest.json` belongs to a different run (including `seeds`, `base_dir`, exact adapter weight digests, or `concurrency` in strict mode). External `--base-dir` is strictly read-only (`cache_only=True`, no lockfiles or predictions written into `base_dir`). Formal paired runs lock `concurrency` in per-trial cache checks; `--allow-mixed-concurrency` seamlessly resumes a strict run with a different concurrency while reusing all valid terminal outcomes (pass, fail, and `timed_out=True`) identically without selective re-rolling. Trials that hit a grader infrastructure error (`grade_infra_error=True`) persist their generated `model_patch` / `final_solution` before grading and are re-graded in place on resume without re-running vLLM, rather than being misclassified as model failures.
- **Sandbox boundary**: Historical V5 runs executed under an earlier mount-only rollout wrapper without outbound network namespace isolation (so historical mount-only official Docker rescoring serves as an exploratory falsification check). Current code fails closed before rollout unless Linux `bubblewrap` mount/PID/IPC/network isolation (`--unshare-net`, `bwrap_netns` / `bwrap_netns_uid` in `isolation_status()`), a private per-trial Unix-socket `CaptureProxy` bridge, delegated cgroup-v2 CPU/memory/PID/I/O quotas, and a tmpfs workdir are active. Every subsequent single-file, repository, and SWE grader independently fails closed unless it can enter a fresh bubblewrap user/mount/PID/IPC/network namespace with read-only interpreter/venv mounts, dropped capabilities, and `no_new_privs`. Note that `oca/verl_bridge/` is **experimental** and not end-to-end verified on a live veRL cluster.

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
