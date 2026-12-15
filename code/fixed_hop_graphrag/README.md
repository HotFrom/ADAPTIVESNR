# Fixed-hop GraphRAG and AdaptiveAEC Runner

This directory contains the recovered historical runner and original evaluators,
preserved byte for byte. See the repository README and
`docs/ORIGINAL_IMPLEMENTATION.md` for checksums and the restoration boundary.

## Core files

- `run_fixed_hop_graphrag.py`: shared runner for fixed-hop and AdaptiveAEC hmax experiments.
- `generation_eval_fixedhop_metrics.py`: LLM-based answer correctness evaluation helper.
- `eval_hotpotqa_em_f1.py`: HotpotQA exact-match/F1 helper.

## Required workspace format

The runner operates on a prebuilt KG workspace with these files:

- `vdb_entities.json`
- `vdb_relationships.json`
- `kv_store_text_chunks.json`

These are the same artifact names produced by the LightRAG-style indexing pipeline used in the experiments. The retrieval controller in this runner does not call OpenIE or rebuild the graph; it reads the saved graph/text artifacts and applies fixed-hop or AdaptiveAEC traversal.

## Main AdaptiveAEC hmax=6 command

```bash
python code/fixed_hop_graphrag/run_fixed_hop_graphrag.py \
  --mode adaptive_snr \
  --workspace <WORKSPACE>/<DATASET_OR_BOOK> \
  --questions <QUESTIONS_JSON> \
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
  --snr_min_chunks 0
```

The implementation keeps the legacy option names `--mode adaptive_snr` and `--snr_*` for compatibility with the original experiment scripts. In the paper and public documentation, the controller is referred to as AdaptiveAEC.

Add `--no_llm` to run retrieval-only. For answer generation, set `LLM_API_KEY` or pass `--api_key_file` and configure `--llm_model` / `--llm_base_url` for your provider.

Do not pass `--llm_api_key`: the original runner serializes CLI arguments into
its output configuration. Use an environment variable or an external key file.
`--source` is an output label, not a question filter or a graph router. For Novel
or per-question graphs, invoke the same runner with matching questions and
workspace. Retained hops do not reset the cumulative skip counter.

The legacy `snr_min_relations`, `snr_min_chunks`, and `chunk_utility_floor` fields
remain in the original CLI but do not affect its active hop-level path.
The root `Evaluation/` dependency modules and `requirements-evaluation.txt`
are required for the GraphRAG-Bench LLM evaluator; the retrieval runner and
HotpotQA evaluator themselves use only the standard library.

## Cost-matched compact setting

```bash
--entity_top_k 8 --relation_top_k 8 --chunk_top_k 4
```
