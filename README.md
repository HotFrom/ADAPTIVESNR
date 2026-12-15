# AdaptiveAEC v2.0: Adaptive Evidence Control for Fixed-Hop GraphRAG

**Second edition** · [Revised paper (PDF)](docs/AdaptiveAEC-v2.0.pdf) · [HotpotQA evaluation data](datasets/hotpotqa_sample2000/)

AdaptiveAEC v2.0 is the second version of the authors' manuscript and
reproducibility materials. It corrects the description of the scoring rules
and the released HotpotQA sample. The retrieval and evaluation code is unchanged.

- **Paper:** Section 3.4 now describes the weighted scores used in the original
  implementation, including the unclipped MetaQA noise term and the 0.20
  signed-utility threshold. See the [MetaQA settings](docs/METAQA_ORIGINAL.md).
- **Data:** The 2,000 HotpotQA question IDs match the archived evaluation
  records in order. Each question has its own context. The
  [previous pooled sample](https://github.com/HotFrom/ADAPTIVESNR/tree/f37ceec6b6fd37bce90b32ce8559871121707bd8/datasets/hotpotqa_sample2000)
  used a different selection and should not be used to reproduce Table 5.

## Original implementation

This repository publishes the recovered historical implementation, not a
reimplementation of the equations from the manuscript. The original LLM
retrieval/generation runner, its two evaluators, and the recovered MetaQA
scientific files are preserved byte for byte. New scripts only supply portable
paths and explicit launch settings.

The existing public LLM runner was already the recovered `5ccb1ec1...` version.
The restoration adds the missing evaluation dependencies, the original MetaQA
entrypoint, source checksums, and offline regression tests; it does not replace
that correct runner with the later equation-only support package.

See [source identity and restoration scope](docs/ORIGINAL_IMPLEMENTATION.md),
[original MetaQA protocol](docs/METAQA_ORIGINAL.md), and
[original GraphRAG-Bench evaluation](docs/EVALUATION_ORIGINAL.md).

## Verify the original code

Use **Python 3.10 or newer**. Retrieval-only runs, MetaQA, HotpotQA lexical
scoring, and the offline tests need only the standard library.

```bash
python3 scripts/verify_original_sources.py
python3 -m unittest discover -s tests -v
```

These checks do not call a model API, download a model, or evaluate a real
benchmark. `original_sources.json` records the SHA256 of each preserved source.

## Repository layout

```text
code/fixed_hop_graphrag/  Original shared LLM runner and two evaluators
code/metaqa/              Original MetaQA experiment files and input loader
Evaluation/               Original evaluator dependency modules
scripts/                  Portable launchers and source verification
tests/                    Offline source/behavior regression tests
datasets/                 Medical, Novel, and per-question HotpotQA data
docs/                     Revised paper, provenance, and execution instructions
```

## Fixed-hop GraphRAG and AdaptiveAEC

Both modes execute the same unchanged historical file:
`code/fixed_hop_graphrag/run_fixed_hop_graphrag.py`.

The required prebuilt graph workspace contains:

```text
vdb_entities.json
vdb_relationships.json
kv_store_text_chunks.json
```

The runner reads these artifacts; it does not rebuild the graph. Use the same
graph, questions, seed settings, caps, prompt, and generation backend when
comparing fixed and adaptive retrieval.

For retrieval-only AdaptiveAEC:

```bash
WORKSPACE=/path/to/graph \
QUESTIONS=/path/to/questions_for_this_graph.json \
SOURCE=Medical \
bash scripts/run_graphrag_original.sh
```

For the fixed-hop controls:

```bash
for h in 1 2 4 6; do
  MODE=fixed HOPS="$h" \
  WORKSPACE=/path/to/graph \
  QUESTIONS=/path/to/questions_for_this_graph.json \
  SOURCE=Medical \
  bash scripts/run_graphrag_original.sh
done
```

The launcher defaults to `NO_LLM=1` and explicitly supplies the historical
adaptive settings `tau=0.35, delta=0.65, patience=2, H=6, min_steps=0`.
It also supplies the original seed/frontier/packing defaults:
`8/128` seeds/frontier cap, `64/64` scanned/packed relations,
`16/8` scanned/packed chunks, and `64` packed entities.
The raw runner's parser defaults (`tau=0.20, min_steps=2`) are not this launch
profile. Legacy `--mode adaptive_snr` and `--snr_*` names remain unchanged.

`PYTHON`, `MODE`, `HOPS`, `PATIENCE`, `START_INDEX`, `LIMIT`,
`OUT`, `RUN_NAME`, and the corresponding `*_TOP_K`/`*_SCAN_K` variables
can be set explicitly. Keep identical non-controller settings across controls.
No setup questions are skipped implicitly; if a comparison excludes a setup
prefix, set `START_INDEX` explicitly and use the same split in both conditions.
Resume is opt-in with `RESUME=1`; use a new output directory after changing any
model, graph, prompt, or parameter rather than reusing incompatible predictions.

### Multi-graph datasets: do not confuse source labels with routing

`--source` labels output; it does **not** filter the questions or choose a
different graph. The provided Novel question file has 2,010 rows across 20 book
sources. Split questions by book and run each subset with that book's graph.
Do not pass a whole multi-graph question file to one arbitrary graph workspace.
The same shared original runner is used for every graph; no alternate scorer or
packer is introduced. Evaluate per-source outputs without silently merging or
deduplicating question IDs across books.

For **HotpotQA**, pair each [question](datasets/hotpotqa_sample2000/Datasets/Questions/hotpotqa_questions.json)
with the [corpus row](datasets/hotpotqa_sample2000/Datasets/Corpus/hotpotqa.json)
whose `corpus_name` equals the question's `source` (also its `id`). With the
full question file, set `START_INDEX` to the zero-based **sample row**, `LIMIT=1`,
`SOURCE` to that question's ID, and `WORKSPACE` to its prebuilt graph.

### Generation and credentials

Generation is opt-in:

```bash
export LLM_API_KEY="<your own key>"
NO_LLM=0 LLM_MODEL=deepseek-v4-flash \
LLM_BASE_URL=https://dashscope.aliyuncs.com/compatible-mode/v1 \
WORKSPACE=/path/to/graph \
QUESTIONS=/path/to/questions_for_this_graph.json \
SOURCE=Medical \
bash scripts/run_graphrag_original.sh
```

The launcher preserves the original 512-token answer cap and the original
system/user prompts. Provider/model availability is external to this release.
Generation and LLM judging can incur charges.

Use environment variables or `LLM_API_KEY_FILE` pointing **outside** this
repository. Do not pass credentials with `--llm_api_key`: the unchanged
historical runner serializes its arguments to `run_config.json`. Do not
publish result caches or run configurations containing credentials.

The legacy `run_adaptivesnr_h6_e8r8c4.sh` is a compact **8/8/4-cap variant**,
not the default profile above; it generates answers unless `NO_LLM=1` is set.
The other two legacy shell names remain compatible retrieval-only entrypoints.

### What the original controller actually does

The active adaptive branch scores each exposed hop, retains or skips its
evidence, and continues until its cumulative skip budget is exhausted or the
graph/max-hop condition ends expansion. Retained frontiers do not reset the
skip count. The historical relation order, fixed relation/chunk packer,
minimum-chunk fallback, best-relation fallback, prompt, and error handling are
preserved, not replaced with the later equation-only controller.

`snr_min_relations`, `snr_min_chunks`, and `chunk_utility_floor` are legacy
CLI fields; the active hop-level `retrieve_context` path does not call the old
relation/chunk adaptive selector functions that use them.

Outputs live under `OUT/RUN_NAME/SOURCE/`:

```text
predictions_<source>.json
query_metrics_<source>.json
retrieval_trace_<source>.json
summary.json
run_config.json
```

## Original MetaQA mechanism experiment

The correct paper-row entrypoint is the unchanged
`run_metaqa_hyperparameter_sensitivity.py` with a **single configuration**.
The other two historical experiment files provide its required functions; their
older standalone modes are not substitutes for this entrypoint.

Obtain the original MetaQA data separately, then:

```bash
python3 scripts/prepare_metaqa_mixed.py \
  --data-root /path/to/metaqa \
  --output /path/to/metaqa/mixed_test_all.json

METAQA_DATA_ROOT=/path/to/metaqa \
bash scripts/run_metaqa_original.sh
```

This preserves the original 39,093-question interleaving and exclusion of the
first 100 questions, leaving 38,993 held-out questions, with
`tau=.05, delta=.95, patience=2, H=3, utility_lambda=.20`.
The original weighted signal, fixed mass normalization, and signed-utility
guard remain intact. They are **not** replaced by equal weights or a no-guard
reconstruction. The 75-configuration grid is available through
`scripts/run_metaqa_sensitivity_original.sh`; neither launcher imposes a
question limit. See [the full protocol](docs/METAQA_ORIGINAL.md).

The recorded original-row reproduction is documented in
[the restoration record](docs/ORIGINAL_IMPLEMENTATION.md). Those historical
results are not represented as a new benchmark run in this update.

## Evaluation

HotpotQA lexical EM/F1 uses the unchanged standard-library helper:

```bash
python3 code/fixed_hop_graphrag/eval_hotpotqa_em_f1.py \
  --data_file /path/to/predictions_HotpotQA.json \
  --output_file /path/to/hotpotqa_metrics.json
```

For the original GraphRAG-Bench LLM evaluator, install the optional dependencies:

```bash
python3 -m pip install -r requirements-evaluation.txt
bash scripts/eval_graphrag_original.sh --help
```

Its original `Evaluation.metrics` and `Evaluation.llm` dependencies are now
included. The launcher explicitly selects the historical judge model and
`bge-m3`, rather than the evaluator parser's different defaults. The embedding
model must already exist locally. See
[the evaluator instructions](docs/EVALUATION_ORIGINAL.md) before sending any
API requests. Dependency installation alone is not an environment freeze or a
claim that historical model outputs are reproducible.

## Data and release boundaries

The [HotpotQA sample](datasets/hotpotqa_sample2000/hotpotqa_dev_sample2000_seed42_metadata.json)
comes from the fullwiki development split (`hotpot_dev_fullwiki_v1.json`).
Of 7,405 rows, 7,395 had nonempty contexts. We sampled 2,000 eligible indices
without replacement using Python's `random.Random(42).sample`, then sorted them
in ascending order. [These indices](datasets/hotpotqa_sample2000/raw/sample_indices_seed42.json)
are zero-based positions in the **original 7,405 rows**, not in the filtered
list or the released sample.

Medical and Novel are unchanged. Dataset components retain their original
licenses. This release does not include model weights, graph workspaces,
credentials, predictions, or new benchmark results.
