# Anonymous Review Artifact

This repository contains an anonymized implementation of the fixed-hop GraphRAG and AdaptiveSNR hmax=6 experiments used in the submission, together with the benchmark data files needed to reproduce the reported runs.

## Contents

- `code/fixed_hop_graphrag/`: fixed-hop GraphRAG runner, AdaptiveSNR hop-stop runner, evaluation helpers, and launch scripts.
- `datasets/graphrag_bench/Datasets/`: GraphRAG-Bench Medical and Novel corpus/question files used by the experiments.
- `datasets/hotpotqa_sample2000/`: sampled HotpotQA dev split used by the benchmark scripts.
- `scripts/`: clean entrypoints with relative paths for anonymous review.
- `docs/`: notes on anonymization and reproducibility.

## Main experiments

Fixed-hop baselines use the same graph construction and final packer, changing only the maximum expansion depth.

AdaptiveSNR hmax=6 uses hop-level control over the same fixed-hop backbone. The controller decides whether to retain each hop and whether to continue, without changing the graph ranking and packing logic outside the hop-retention decision.

Default parameters for the hmax=6 AdaptiveSNR setting:

```bash
--fixed_hops 6 \
--snr_tau 0.35 \
--snr_delta 0.65 \
--snr_stop_patience 2 \
--snr_min_steps 0 \
--chunk_utility_floor 0.10
```

The compact Medical setting used for cost-matched comparison additionally uses:

```bash
--entity_top_k 8 --relation_top_k 8 --chunk_top_k 4
```

## Data

The Medical and Novel data are included in `datasets/graphrag_bench/Datasets/`. HotpotQA is provided as the prepared 2,000-question sample in `datasets/hotpotqa_sample2000/` to avoid distributing the full raw HotpotQA dump in the review artifact. The original HotpotQA dataset should be obtained from its official source for full-data reproduction.

## Anonymity

This artifact intentionally removes author names, local machine paths, server addresses, credentials, API keys, logs, model checkpoints, generated predictions, and cached workspaces. Configure your own model endpoint and embedding model path through environment variables or command-line arguments before running.
