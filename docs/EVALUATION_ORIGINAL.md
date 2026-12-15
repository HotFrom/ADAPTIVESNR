# Original evaluation chain

The three existing files under `code/fixed_hop_graphrag/` are retained byte for
byte. This update supplies the missing imported evaluation helpers; it does not
replace the original scorer, prompts, answer normalization, aggregation, or
retrieval method with a reconstruction.

## Source identity

The following existing entrypoints match the recovered anonymous review release:

| File | SHA256 |
| --- | --- |
| `run_fixed_hop_graphrag.py` | `5ccb1ec10b554c99655adfb26bf6579f073a917427a43d205d2e07b98a783fc7` |
| `generation_eval_fixedhop_metrics.py` | `7693367d4fd9fb133d93b399c9c5100964694578659d4f1f32f67ce4ca13970b` |
| `eval_hotpotqa_em_f1.py` | `3cc954ef8ae0ed08b16b57300de6056636be38448b4dd0bb9f25d7bc336c0260` |

The eleven files in `Evaluation/metrics/` and `Evaluation/llm/` were copied without
content or end-of-file changes from the original project `Evaluation/` tree.
Every file has the same SHA256 in both retained historical vendor snapshots:

- `musique_cloud_dualgpu_20261029/frozen_release/vendor/GraphRAGBenchmark/Evaluation/`
- `llm_p1_skip_continue_20261027/frozen/aaai_paper_index_v2/vendor/GraphRAGBenchmark/Evaluation/`

These are snapshot identifiers, not additional download or runtime paths.
The original anonymous release omitted these imports. The new
`Evaluation/__init__.py` only makes the vendored namespace importable.

| Imported helper | SHA256 in the original tree and both snapshots |
| --- | --- |
| `llm/__init__.py` | `a4be78b8d4972a02ecbb68caab57ded9396478ee3c0d48fdf0a83ee5f93687cc` |
| `llm/ollama_client.py` | `8f7c4d0e242cfa84bcd0acea0a5ccb36974974a03007fa0d9e17569edf508b95` |
| `metrics/__init__.py` | `5cdd3923d9847c089b0850444337a88dbe1e5f5adbeb20cf919a14742bdb22e8` |
| `metrics/answer_accuracy.py` | `375d5eb89707c4d7f3015573e11dac636ad6a9203ce970387902b96d62dcfe8b` |
| `metrics/context_relevance.py` | `631af99540a042aa170478b65d5f143b73d1cac0706a5ab02df4cec5dc508984` |
| `metrics/context_relevance_v2.py` | `87081096bafbec99e58006c5e7803968737fc6daf33540ad330966ccff4780ac` |
| `metrics/coverage.py` | `d0019ef32dd3d352e7f895b030c18aa31b85cbf40907dee34c2a6779eaf6f5b9` |
| `metrics/evidence_recall.py` | `7fdf6115ac009453843b64f3c447267fc39ccf0847215736967e32ec6fc58ff6` |
| `metrics/faithfulness.py` | `9f4c127edbb673b516228e5bf991f02fc8b7f800a0d27e7cce249d06402158eb` |
| `metrics/rouge.py` | `d93ef904bc13bc798c740cfff08ebe1fc56318b90bfd058b31d169888eb2de5c` |
| `metrics/utils.py` | `f461b55bc5c4a63b5d36a1edc27ced9e42a5041b2bb38000ba375cc7b25acc66` |

## Dependencies

Retrieval-only runs and the original HotpotQA lexical scorer use only the Python
standard library. The original GraphRAG-Bench LLM evaluator additionally imports
the optional packages in `requirements-evaluation.txt`:

```bash
python -m pip install -r requirements-evaluation.txt
```

`sentence-transformers` supplies the embedding backend and its PyTorch and
Transformers dependencies. The metric package's original `__init__.py` eagerly
imports all metric helpers, including ROUGE and JSON-repair helpers, even when
only answer correctness is requested. Those imports are deliberately not pruned
or rewritten. No original dependency lock was recovered, so dependency versions
are not presented as historically pinned.

## GraphRAG-Bench: explicit, paid evaluation

Set `LLM_API_KEY` through your shell or a secret manager. Do not write real
credentials into scripts, commands, committed files, example files, or result
artifacts. The wrapper reads the key from the environment, as the original
evaluator does; it never includes the key in its argument list.

Configure your provider and the original model family:

```bash
export EVAL_BASE_URL='https://your-provider.example/v1'
export EVAL_MODEL='deepseek-v4-flash'
export EVAL_EMBEDDING_MODEL='BAAI/bge-m3'
```

The original recovered launch scripts explicitly selected DeepSeek-V4-Flash and
BGE-M3; they did not use the evaluator's default `gpt-4o-mini` and
`BAAI/bge-large-en-v1.5`. The wrapper therefore passes those original selections
explicitly. `EVAL_EMBEDDING_MODEL` may instead be a local BGE-M3 directory. The
original evaluator sets `local_files_only=True`: download/cache the model
separately before evaluation. The wrapper does not add model downloads.

Run only when you intend to incur provider charges and use compute resources:

```bash
bash scripts/eval_graphrag_original.sh \
  results/example/Medical/predictions_Medical.json \
  results/example/Medical/evaluation_Medical.json \
  --query_metrics_file results/example/Medical/query_metrics_Medical.json
```

The entrypoint is resolved relative to the wrapper, so the wrapper also works
from another working directory when called by its absolute path. Input and output
paths are interpreted relative to the caller's working directory. Running the
wrapper with no arguments or `--help` only prints usage; it cannot start an API
request or download a model.

The wrapper sets `PYTHONPATH` to this repository, then executes the unchanged
`generation_eval_fixedhop_metrics.py`. It passes the recovered evaluation launch
settings: API mode, model/embedding selection, ten concurrent samples, 900-second
sample timeout, 180-second request timeout, five sample retries, five-second base
retry delay, `--disable_thinking`, and detailed output. Concurrency is an
operational setting and can be overridden with `EVAL_MAX_CONCURRENT`; the
historical launch scripts used both ten and twenty concurrent samples. Additional
original evaluator flags can be passed after the output path.

This evaluator's GraphRAG-Bench Accuracy is the original answer-correctness
implementation: factuality and embedding similarity are combined with the
original weights and prompts. It is not replaced by a new binary judge or by
lexical F1.

## HotpotQA: original lexical scorer

The original HotpotQA evaluator needs neither an API key nor an embedding model:

```bash
python code/fixed_hop_graphrag/eval_hotpotqa_em_f1.py \
  --data_file results/example/HotpotQA/predictions_HotpotQA.json \
  --output_file results/example/HotpotQA/evaluation_HotpotQA.json
```

## Validation boundary and secret handling

Source identity, syntax, local imports where dependencies are available, and
entrypoint wiring can be checked without API calls. Such checks are not a new
benchmark run and do not establish numerical reproduction of the published
scores. No graph building, answer generation, scoring requests, or model
downloads are required for these checks.

The untouched historical retrieval runner serializes its command-line arguments
into `run_config.json`. In particular, do not pass its `--llm_api_key` argument;
use `LLM_API_KEY` instead and do not publish runtime configurations, predictions,
or caches containing credentials or private paths. This restoration does not
silently alter that historical code behavior.
