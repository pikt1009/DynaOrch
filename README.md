# DynaOrch

**DynaOrch: World-Model-Guided Dual-Timescale LLM Orchestration for the Satellite Edge–Cloud Continuum**

This repository contains the core source code, experiment runners, and configurations for **DynaOrch**, a dual-timescale orchestration framework that jointly coordinates request routing and model residency across resource-constrained satellite-edge and ground-cloud tiers.

## Overview

- **Fast timescale (request routing):** Combines calibrated capability/difficulty estimation (with optional budgeted probing), a learned GRPO-trained top-$K$ shortlist proposer, and a frozen recurrent state-space world model (RSSM) to evaluate feasible placements over common-random-number (CRN) shared-workload rollouts under parent-scoped execution contracts. The planning objective balances expected utility against constraint violations and latency tail risk ($\mathrm{CVaR}_{0.95}$).
- **Slow timescale (model residency):** Performs cost-aware blue–green residency transitions over verified full-precision and quantized edge pools only when forecasted multi-request gains clear staging overhead and hysteresis margins, respecting coexistence memory budgets.
- **Online causal feedback:** Updates per-instance latency residual biases and Lagrangian dual multipliers strictly from completed calls without retraining neural weights.

## Repository Structure

```text
DynaOrch/
├── src/wmsched_llm/              # Core Python package (routing, world model, difficulty,
│                                 #   multinode replay, orchestration, safety, profiling)
├── configs/                      # Model pool, world model, GRPO, difficulty & profiling YAML configs
├── scripts/                      # Training, export, smoke-test & orchestration scripts
├── tests/                        # Unit and integration tests
├── experiments/
│   ├── core_runners/             # Paper experiment runners & locked config metadata JSONs
│   ├── baselines_and_visual/     # Matched text baselines (Analytic, Online LP, etc.) & RSVQA-LR replay
│   └── evaluation/               # Feasibility sweep, RSVQA stress, closed-loop, 2x2 factorial,
│                                 #   whole-trace residency, ablation & figure plotting scripts
├── demo.py                       # Lightweight framework demo
├── pyproject.toml                # Package metadata & dependencies
├── pytest.ini                    # Test configuration
├── quickstart.sh                 # Environment bootstrap script
└── setup_path.py                 # Helper for local source imports
```

## Installation

Python `>= 3.10` is recommended.

```bash
git clone https://github.com/pikt1009/DynaOrch.git
cd DynaOrch
pip install -e .
```

Optional extras (for serving backends or testing):

```bash
pip install -e ".[dev]"
pip install -e ".[vllm]"
```

## Key Configuration Files

| File | Description |
| :--- | :--- |
| `configs/model_pool.yaml` | Registered model tiers, quantization formats, and node capacities |
| `configs/world_model_autodl_v2.yaml` | RSSM world-model architecture and offline training settings |
| `configs/dispatch_exact_grpo_v1.yaml` | GRPO shortlist proposer training configuration |
| `configs/difficulty_probe.yaml` | Calibrated difficulty estimator and optional probe settings |
| `configs/profile_autodl_rtx4080super.yaml` | Hardware profiling target configuration |
| `experiments/core_runners/text_s32_metadata.json` | Locked text-routing runtime configuration |
| `experiments/core_runners/visual_s32_metadata.json` | Locked RSVQA-LR visual-routing runtime configuration |

## Datasets & Base Models (Excluded)

By design, this repository **does not include datasets, model weights, checkpoints, or generated trace artifacts**. To reproduce experiments, obtain the public benchmarks and base models separately:

- **Benchmarks:** GSM8K, MBPP, RSVQA-LR, XSTest, and CyberSecEval 2.
- **Base models:** Qwen3 / Qwen3-VL model families (configured in `configs/model_pool.yaml`).

Note that some scripts under `experiments/` reference local/cluster paths (e.g., `/path/to/workspace`) from the original execution environment; update those path variables to match your local setup before running.

## License

Released under the [MIT License](LICENSE).
