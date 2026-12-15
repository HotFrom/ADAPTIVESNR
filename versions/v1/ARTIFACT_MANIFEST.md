# Paper-to-Artifact Map

| Paper component | Artifact entrypoint |
| --- | --- |
| Retain--skip--stop rule and cumulative skip budget | `adaptiveaec/controller.py` |
| Observable LLM and MetaQA signal/noise groups | `adaptiveaec/features.py` |
| MetaQA fixed-hop and AdaptiveAEC comparison | `experiments/metaqa/run_metaqa.py` |
| MetaQA per-depth diagnostics | `summary.json` from `run_metaqa.py` |
| 75-configuration MetaQA sensitivity study | `experiments/metaqa/run_sensitivity.py` |
| Fixed-hop GraphRAG and AdaptiveAEC interface | `experiments/fixed_hop_graphrag/run_graphrag.py` |
| HotpotQA lexical EM/F1 | `experiments/fixed_hop_graphrag/eval_hotpotqa.py` |
| Skip/continue behavior and controller invariants | `examples/demo_controller.py`, `tests/` |

The directory is intentionally limited to the proposed control layer and the
minimum experiment adapters needed to inspect it. Public benchmark data,
upstream graph builders, generated workspaces, external baseline repositories,
and result caches are not duplicated.
