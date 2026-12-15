# AdaptiveAEC v2.0: Adaptive Evidence Control for Fixed-Hop GraphRAG

[Paper (v2.0)](docs/AdaptiveAEC-v2.0.pdf) · [Datasets](datasets/) · [Evaluation](docs/EVALUATION_ORIGINAL.md)

**[AdaptiveAEC v1.0](versions/v1/)** uses equal-weight averages to estimate signal
and noise at each hop.

**[AdaptiveAEC v2.0](code/)** uses a parameterized scoring formula and includes
the weights and thresholds used in the original experiments. Both versions
share the same hop-by-hop retrieval workflow and retain–skip–stop control strategy.

## Quick verification

Use **Python 3.10 or newer**. Retrieval-only runs, MetaQA, HotpotQA lexical
scoring, and the offline tests need only the standard library.

```bash
# v2.0
python3 scripts/verify_original_sources.py
python3 artifacts/metaqa_table1/verify_results.py
python3 -m unittest discover -s tests -v

# v1.0
bash versions/v1/scripts/run_smoke_test.sh
```

These checks run offline. See [source checksums and reproduction results](docs/ORIGINAL_IMPLEMENTATION.md).

## Repository layout

```text
code/fixed_hop_graphrag/  Shared LLM runner and two evaluators
code/metaqa/              MetaQA experiments and input loader
versions/v1/              Equal-weight controller, runners, tests, and toy data
artifacts/metaqa_table1/  AdaptiveAEC per-query metrics, summary, and verifier
Evaluation/               GraphRAG-Bench evaluator dependencies
scripts/                  Portable launchers and source verification
tests/                    Offline source/behavior regression tests
datasets/                 Medical, Novel, and per-question HotpotQA data
docs/                     Revised paper, provenance, and execution instructions
```

## Fixed-hop GraphRAG and AdaptiveAEC

Both modes use the same runner:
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

### Choosing the graph for each question

`--source` labels output; it does **not** filter the questions or choose a
different graph. The provided Novel question file has 2,010 rows across 20 book
sources. Split questions by book and run each subset with that book's graph.
Use the book and question ID together to distinguish repeated IDs across books.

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

### Frontier control

The active adaptive branch scores each exposed hop, retains or skips its
evidence, and continues until its cumulative skip budget is exhausted or the
graph/max-hop condition ends expansion. Retained frontiers do not reset the
skip count. Fixed and adaptive runs share the relation order, context packer,
fallbacks, and generation prompt.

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

## MetaQA mechanism experiment

### Check the AdaptiveAEC row in Table 1

The [per-query CSV](artifacts/metaqa_table1/query_metrics.csv) reports metrics for
all 38,993 held-out questions from the October 2026 AdaptiveAEC reference run.
Each row gives the zero-based mixed-test index, question
ID, hop count, and nine metrics. The [verifier](artifacts/metaqa_table1/verify_results.py)
checks the CSV and recomputes all nine means against the [summary](artifacts/metaqa_table1/summary.json)
without downloading MetaQA or running retrieval:

```bash
python3 artifacts/metaqa_table1/verify_results.py
```

### Run retrieval from the MetaQA source data

For the AdaptiveAEC row in Table 1, the launcher runs
`run_metaqa_hyperparameter_sensitivity.py` with a single configuration.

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
The [MetaQA protocol](docs/METAQA_ORIGINAL.md) gives the signal weights,
mass normalization, and signed-utility threshold. Run the 75-configuration grid with
`scripts/run_metaqa_sensitivity_original.sh`; neither launcher imposes a
question limit.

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

The launcher sets the judge model and uses a local copy of `bge-m3`.
See [evaluation settings and setup](docs/EVALUATION_ORIGINAL.md) for details.

## Datasets

The repository includes [GraphRAG-Bench Medical and Novel](datasets/graphrag_bench/)
and the [per-question HotpotQA sample for Table 5](datasets/hotpotqa_sample2000/).
Download MetaQA separately using the [data preparation instructions](docs/METAQA_ORIGINAL.md#public-data-and-original-question-order).

The [HotpotQA sample](datasets/hotpotqa_sample2000/hotpotqa_dev_sample2000_seed42_metadata.json)
comes from the fullwiki development split (`hotpot_dev_fullwiki_v1.json`).
Of 7,405 rows, 7,395 had nonempty contexts. We sampled 2,000 eligible indices
without replacement using Python's `random.Random(42).sample`, then sorted them
in ascending order. [These indices](datasets/hotpotqa_sample2000/raw/sample_indices_seed42.json)
are zero-based positions in the **original 7,405 rows**, not in the filtered
list or the released sample.

The [earlier pooled sample](https://github.com/HotFrom/ADAPTIVESNR/tree/f37ceec6b6fd37bce90b32ce8559871121707bd8/datasets/hotpotqa_sample2000)
contains a different set of questions. Use the per-question sample above for Table 5.

Datasets retain their original licenses. Supply prebuilt graph workspaces and
model access separately.
