# DynaOrch

**DynaOrch: World-Model-Guided Dual-Timescale LLM Orchestration for the Satellite Edge–Cloud Continuum**

This repository provides the **complete source code, configurations, experiment runners, manuscript result tables, standalone figure-plotting suite, and direct download links to all raw replay data, GPU profiling tables, processed benchmark splits, and trained checkpoints** needed to reproduce the results reported in the manuscript.

- **Repository:** https://github.com/pikt1009/DynaOrch
- **Data & Checkpoints Release:** https://github.com/pikt1009/DynaOrch/releases/tag/v1.0.0
- **Machine-Readable Manifest:** [`DATA_MANIFEST.json`](DATA_MANIFEST.json)
- **Citation Metadata:** [`CITATION.cff`](CITATION.cff) (ready for persistent DOI archiving via Zenodo)

---

## Framework Overview

- **Fast timescale (request routing):** Combines calibrated capability/difficulty estimation (with optional budgeted probing), a GRPO-trained top-$K$ shortlist proposer, and a frozen recurrent state-space world model (RSSM) to evaluate feasible placements over common-random-number (CRN) shared-workload rollouts under parent-scoped execution contracts. The planning objective balances expected utility against constraint violations and latency tail risk ($\mathrm{CVaR}_{0.95}$).
- **Slow timescale (model residency):** Executes cost-aware blue–green residency transitions over verified full-precision (BF16) and quantized edge pools only when forecasted multi-request gains clear staging overhead and hysteresis margins, respecting coexistence memory budgets.
- **Online causal feedback:** Updates per-instance latency residual biases and Lagrangian dual multipliers strictly from completed calls without retraining neural weights.

---

## Repository Structure

```text
DynaOrch/
├── src/wmsched_llm/              # Complete core package (all modules: routing, world model,
│                                 #   difficulty/probe, multinode replay, residency, safety, profiling)
├── configs/                      # Model pool, world model, GRPO, difficulty & profiling YAML configs
├── scripts/                      # Training, export, smoke-test & download_release_data.py
├── tests/                        # Unit and integration tests
├── experiments/
│   ├── core_runners/             # Locked paper experiment runners & runtime metadata JSONs
│   ├── baselines_and_visual/     # Matched baselines (Analytic, Online LP, MixLLM, BEST-Route,
│   │                             #   HybridFlow) & RSVQA-LR visual replay/export scripts
│   ├── evaluation/               # Closed-loop holdout, ablations, feasibility sweep, RSVQA stress,
│   │                             #   2x2 factorial, whole-trace residency, tuning & supplement scripts
│   └── figures/                  # Standalone relative-path plotting suite for Figures 5–12
│                                 #   (each folder contains its own CSVs + plot_figXX.py)
├── results/                      # Verified summary CSVs/JSONs backing Tables 3–14 & Figures 5–12
│   ├── text_holdout/             # Table 4, Figure 5
│   ├── common_text/              # Table 5, Figures 6–7
│   ├── vision_rsvqa/             # Table 6
│   ├── ablation/                 # Tables 7–8, Figures 8–10
│   ├── residency/                # Tables 9–11, Figures 11–12
│   └── safety_robustness_overhead/ # Tables 12–14 & predictor diagnostics
├── DATA_MANIFEST.json            # Direct download URLs, byte sizes, SHA256s for Release v1.0.0
├── CITATION.cff                  # Standard citation metadata for GitHub / Zenodo DOI
├── demo.py                       # Lightweight framework demo
├── pyproject.toml                # Package metadata & dependencies
├── pytest.ini                    # Test configuration
├── quickstart.sh                 # Environment bootstrap script
└── setup_path.py                 # Helper for local source imports
```

---

## Raw Data, GPU Profiles & Trained Checkpoints (Release `v1.0.0`)

Large binary artifacts, raw per-request replay traces, GPU profiling tables, processed benchmark splits, and trained checkpoints are published as **6 modular archives** on [GitHub Release `v1.0.0`](https://github.com/pikt1009/DynaOrch/releases/tag/v1.0.0) (total **56.87 MB**, checksums in [`SHA256SUMS.txt`](https://github.com/pikt1009/DynaOrch/releases/download/v1.0.0/SHA256SUMS.txt)):

| Part | Archive (Direct Download Link) | Size | SHA256 (prefix) | Contents & Manuscript Coverage |
| :---: | :--- | :---: | :---: | :--- |
| **01** | [`01_trained_checkpoints.tar.gz`](https://github.com/pikt1009/DynaOrch/releases/download/v1.0.0/01_trained_checkpoints.tar.gz) | 6.81 MB | `802f6fbeda28fa4c` | Trained RSSM world model, GRPO shortlist proposer (`best.pt`, `actor.pt`), difficulty/probe checkpoints (`final_v6`, `stage2_probe_guarded`), visual world model/residual, MixLLM checkpoint. (**Tables 4–14; Figs. 5–12**) |
| **02** | [`02_gpu_profiles_and_inputs.tar.gz`](https://github.com/pikt1009/DynaOrch/releases/download/v1.0.0/02_gpu_profiles_and_inputs.tar.gz) | 13.01 MB | `c8fe424c7abc5f34` | Measured RTX 4080 Super (32 GB vGPU) profiles, GSM8K & MBPP per-tier GPU outcome parquets, full dispatch & semantic feature tensors, GRPO init inputs, formal load/warmup telemetry JSONs. (**Table 3; Tables 4–11; Figs. 5–12**) |
| **03** | [`03_visual_rsvqa_and_baselines_raw.tar.gz`](https://github.com/pikt1009/DynaOrch/releases/download/v1.0.0/03_visual_rsvqa_and_baselines_raw.tar.gz) | 1.16 MB | `6cf68acf5907dadb` | RSVQA-LR validation/test replay tensors, per-decision parquets, visual profile pairs, BEST-Route raw samples, HybridFlow parent subtask profiles. (**Tables 5–6**) |
| **04** | [`04_raw_replay_traces_and_parquets.tar.gz`](https://github.com/pikt1009/DynaOrch/releases/download/v1.0.0/04_raw_replay_traces_and_parquets.tar.gz) | 6.18 MB | `ca723eb3e823bce7` | Raw per-request replay outputs: holdout seeds 2026–2028, Analytic, Online LP, common text/GSM8K/visual s32 parquets, ablation outputs, whole-trace parents, XSTest live drafts, supplement branch logs. (**Tables 4–14; Figs. 5–12**) |
| **05** | [`05_benchmarks_processed_splits.tar.gz`](https://github.com/pikt1009/DynaOrch/releases/download/v1.0.0/05_benchmarks_processed_splits.tar.gz) | 26.77 MB | `aea77d3f03711434` | Processed GSM8K, MBPP, and BurstGPT splits plus difficulty labels, probe caches, routing replay artifacts, and world-model training replay tensors. (**Offline training & splits**) |
| **06** | [`06_frozen_predictor_audit_bundle.tar.gz`](https://github.com/pikt1009/DynaOrch/releases/download/v1.0.0/06_frozen_predictor_audit_bundle.tar.gz) | 2.93 MB | `df265aae5eb6e3cc` | Frozen test workload tensor, workload metadata, quality reference JSON, and summary files for the closed-loop historical holdout audit. (**Table 4; Fig. 5**) |

### One-Command Download & SHA256 Verification

Use the zero-dependency helper script to download and verify all (or selected) release archives into `release_data/`:

```bash
# List all parts and URLs
python scripts/download_release_data.py --list

# Download, verify SHA256, and extract all 6 archives
python scripts/download_release_data.py --all

# Or download specific parts only (e.g., checkpoints + raw traces)
python scripts/download_release_data.py --parts 01 04
```

### Upstream Public Models & Benchmarks (Not Mirrored)

The **~41 GB** unmodified open-weight base LLM/VLM checkpoints and original third-party benchmark datasets are obtained directly from their official public sources:

- **Base models (HuggingFace):**
  - [Qwen/Qwen3-0.6B](https://huggingface.co/Qwen/Qwen3-0.6B), [Qwen/Qwen3-1.7B](https://huggingface.co/Qwen/Qwen3-1.7B), [Qwen/Qwen3-4B](https://huggingface.co/Qwen/Qwen3-4B), [Qwen/Qwen3-8B](https://huggingface.co/Qwen/Qwen3-8B)
  - [Qwen/Qwen3-VL-2B-Instruct](https://huggingface.co/Qwen/Qwen3-VL-2B-Instruct), [Qwen/Qwen3-VL-4B-Instruct](https://huggingface.co/Qwen/Qwen3-VL-4B-Instruct)
  - [Qwen/Qwen3Guard-Gen-0.6B](https://huggingface.co/Qwen/Qwen3Guard-Gen-0.6B)
- **Public benchmarks:**
  - [GSM8K](https://github.com/openai/grade-school-math) | [MBPP](https://github.com/google-research/google-research/tree/master/mbpp) | [RSVQA-LR](https://rsvqa.sylvainlobry.com/) | [XSTest](https://github.com/paul-rottger/xstest) | [BurstGPT](https://github.com/HPMLL/BurstGPT)

---

## Installation & Quickstart

Python `>= 3.10` is recommended.

```bash
git clone https://github.com/pikt1009/DynaOrch.git
cd DynaOrch
pip install -e ".[dev]"
```

### 1. Regenerate All Manuscript Data Figures (Figures 5–12)

All plotting scripts use relative paths and dynamically read their bundled CSVs (no GPU or release download needed):

```bash
python experiments/figures/run_all_figures.py
```

### 2. Run Unit Tests

```bash
pytest
```

### 3. Re-run Replay Experiments

Download the release archives (`python scripts/download_release_data.py --all`). Note that some archived cluster runner scripts under `experiments/core_runners/`, `experiments/baselines_and_visual/`, and `experiments/evaluation/` retain original workspace path variables (e.g., `/root/autodl-tmp/...`) documenting the exact execution layout; point those path constants to `release_data/extracted/` to re-run them locally.

---

## Persistent Archiving (DOI)

GitHub Release [`v1.0.0`](https://github.com/pikt1009/DynaOrch/releases/tag/v1.0.0) includes [`CITATION.cff`](CITATION.cff), [`DATA_MANIFEST.json`](DATA_MANIFEST.json), and all 6 versioned raw-data/checkpoint archives so it can be archived directly via **Zenodo** (GitHub → Zenodo integration) to mint a permanent citable DOI.

## License

Released under the [MIT License](LICENSE).
