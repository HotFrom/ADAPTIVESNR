# AdaptiveAEC: Adaptive Evidence Control for Fixed-Hop GraphRAG

This repository is a public backup for the fixed-hop GraphRAG and AdaptiveAEC experiments.

AdaptiveAEC is a lightweight retrieval-control method for graph-based retrieval augmented generation. Instead of always expanding a graph to a fixed depth, AdaptiveAEC estimates the marginal evidence density of each expansion step and decides whether to retain the current hop and whether to continue exploring later hops. This separates evidence selection from continuation: a low-density hop can be skipped without immediately stopping, while persistent low-utility expansions trigger early stopping.

The repository focuses on the fixed-hop GraphRAG backbone used in the controlled experiments. It includes the shared fixed-hop runner, the AdaptiveAEC hmax=6 runner, evaluation helpers, benchmark data files, and clean launch scripts.

## Repository layout

```text
.
├── code/
│   └── fixed_hop_graphrag/
│       ├── run_fixed_hop_graphrag.py
│       ├── generation_eval_fixedhop_metrics.py
│       ├── eval_hotpotqa_em_f1.py
│       └── README.md
├── datasets/
│   ├── graphrag_bench/
│   │   └── Datasets/
│   │       ├── Corpus/
│   │       └── Questions/
│   └── hotpotqa_sample2000/
├── scripts/
│   ├── run_adaptivesnr_h6_retrieval_only.sh
│   ├── run_adaptivesnr_h6_e8r8c4.sh
│   └── run_fixed_hop6_retrieval_only.sh
├── docs/
│   └── ANONYMIZATION.md
├── requirements.txt
└── README.md
```

## What is included

- `run_fixed_hop_graphrag.py`: the main runner for both fixed-hop GraphRAG and AdaptiveAEC.
- `generation_eval_fixedhop_metrics.py`: LLM-based answer correctness evaluation helper.
- `eval_hotpotqa_em_f1.py`: HotpotQA EM/F1 evaluation helper.
- `datasets/graphrag_bench/Datasets/`: Medical and Novel benchmark corpus/question files.
- `datasets/hotpotqa_sample2000/`: the prepared HotpotQA 2,000-question sample used in the experiments.
- `scripts/`: minimal entrypoints with relative paths and no private server configuration.

Generated logs, model checkpoints, vector-store workspaces, API keys, and result caches are intentionally not included.

## Method summary

The runner operates on a prebuilt graph workspace containing entities, relations, and text chunks. For a given question, the fixed-hop baseline expands the graph for a fixed number of hops, collects candidate relations and chunks, and applies the same final context packer under fixed output caps.

AdaptiveAEC uses the same graph artifacts and final packer, but controls expansion online:

1. select seed entities from the question;
2. expand one graph hop at a time;
3. estimate hop-level evidence density from support and noise proxies;
4. decide whether to retain the current hop's evidence;
5. continue if the recent expansion history remains useful, otherwise stop;
6. pack selected relations and chunks into the final QA context.

This design is intended to avoid two failure modes of simple baselines:

- fixed-depth over-expansion, where shallow questions are flooded with irrelevant reachable evidence;
- prefix truncation, where one weak hop prevents useful later evidence from being considered.

## Setup

Create an environment and install the lightweight dependencies:

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

For retrieval-only runs, no LLM provider is required. For answer generation or LLM-based evaluation, configure your own OpenAI-compatible endpoint and API key:

```bash
export LLM_API_KEY=<your_key>
```

You can also pass `--llm_model`, `--llm_base_url`, and `--api_key_file` directly to the runner.

## Required graph workspace

The runner does not rebuild the graph. It expects a prebuilt KG workspace with these files:

```text
vdb_entities.json
vdb_relationships.json
kv_store_text_chunks.json
```

These files are the graph/text artifacts consumed by the fixed-hop and AdaptiveAEC traversal code. If you want to reproduce full QA runs, first build these workspace artifacts with your preferred graph construction pipeline, then pass the workspace path to the runner.

## Running fixed-hop GraphRAG

Retrieval-only fixed-hop hmax=6:

```bash
WORKSPACE=<path_to_workspace> \
QUESTIONS=datasets/graphrag_bench/Datasets/Questions/medical_questions.json \
SOURCE=Medical \
bash scripts/run_fixed_hop6_retrieval_only.sh
```

Equivalent direct command:

```bash
python code/fixed_hop_graphrag/run_fixed_hop_graphrag.py \
  --mode fixed \
  --workspace <path_to_workspace> \
  --questions datasets/graphrag_bench/Datasets/Questions/medical_questions.json \
  --output_root results/fixed_hop6 \
  --run_name fixed_hop6 \
  --source Medical \
  --fixed_hops 6 \
  --no_llm
```

## Running AdaptiveAEC hmax=6

Retrieval-only AdaptiveAEC hmax=6:

```bash
WORKSPACE=<path_to_workspace> \
QUESTIONS=datasets/graphrag_bench/Datasets/Questions/medical_questions.json \
SOURCE=Medical \
bash scripts/run_adaptivesnr_h6_retrieval_only.sh
```

Main parameter bundle:

```bash
python code/fixed_hop_graphrag/run_fixed_hop_graphrag.py \
  --mode adaptive_snr \
  --workspace <path_to_workspace> \
  --questions datasets/graphrag_bench/Datasets/Questions/medical_questions.json \
  --output_root results/adaptivesnr_h6 \
  --run_name adaptivesnr_h6 \
  --source Medical \
  --fixed_hops 6 \
  --snr_tau 0.35 \
  --snr_delta 0.65 \
  --chunk_utility_floor 0.10 \
  --snr_stop_patience 2 \
  --snr_min_steps 0 \
  --snr_min_relations 0 \
  --snr_min_chunks 0 \
  --no_llm
```

The current command-line interface keeps the legacy option names `--mode adaptive_snr` and `--snr_*` for compatibility with the original experiment scripts. In the paper and documentation, this controller is referred to as AdaptiveAEC.

Cost-matched compact setting used for the Medical comparison:

```bash
WORKSPACE=<path_to_workspace> \
QUESTIONS=datasets/graphrag_bench/Datasets/Questions/medical_questions.json \
SOURCE=Medical \
bash scripts/run_adaptivesnr_h6_e8r8c4.sh
```

This corresponds to:

```bash
--entity_top_k 8 --relation_top_k 8 --chunk_top_k 4
```

## Important parameters

| Parameter | Meaning |
| --- | --- |
| `--fixed_hops` | Maximum graph expansion depth. |
| `--mode fixed` | Run the fixed-hop baseline. |
| `--mode adaptive_snr` | Run AdaptiveAEC hop-level control. The option name is kept for script compatibility. |
| `--snr_tau` | Absolute density/utility threshold. Higher values are stricter. |
| `--snr_delta` | Relative degradation tolerance. Lower values are stricter. |
| `--snr_stop_patience` | Number of consecutive weak expansions tolerated before stopping. |
| `--snr_min_steps` | Minimum expansion steps before stopping is allowed. |
| `--chunk_utility_floor` | Minimum chunk-side utility used in the AdaptiveAEC decision. |
| `--entity_top_k` | Final entity cap. |
| `--relation_top_k` | Final relation cap. |
| `--chunk_top_k` | Final chunk cap. |
| `--no_llm` | Run retrieval and context construction without answer generation. |

## Outputs

Each run writes a dataset-specific output directory containing:

```text
predictions_<source>.json
query_metrics_<source>.json
trace_<source>.json
summary.json
run_config.json
```

The most useful retrieval-side metrics are:

- expanded hops;
- accepted hops;
- visited entities;
- scanned relations;
- candidate chunks before top-k packing;
- accepted relations;
- accepted chunks;
- final context tokens;
- retrieval latency split.

These metrics are reported because fixed output caps can hide retrieval-side savings if one only compares final token counts.

## Datasets

This repository includes:

- GraphRAG-Bench Medical corpus/questions;
- GraphRAG-Bench Novel corpus/questions;
- the prepared HotpotQA 2,000-question sample used in the experiments.

The full raw HotpotQA dump is not included due to size. Use the official HotpotQA source if full-data reconstruction is required.

## Public release notes

This public backup has been cleaned before release. It removes:

- author names and local usernames;
- private server addresses and ports;
- passwords and API key files;
- absolute development-machine paths;
- logs, generated predictions, vector-store workspaces, and model checkpoints.

See `docs/ANONYMIZATION.md` for the original cleaning checklist.

## Notes

This repository is designed to make the retrieval-control logic inspectable and runnable. The included scripts are intentionally minimal. Full end-to-end reproduction requires building the graph workspace artifacts before running the fixed-hop or AdaptiveAEC runner.
