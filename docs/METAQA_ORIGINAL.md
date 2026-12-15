# Original MetaQA implementation

This directory restores the historical MetaQA implementation whose source hashes
were frozen during the original-row reproduction. It is not a reconstruction of
the method from later manuscript prose. The three historical experiment files
and the original input loader in `code/metaqa/` are preserved byte for byte.
Only the portable launchers and the thin input-preparation entrypoint are new.
No new benchmark experiment or LLM/API call has been run as part of this restore.

## Source identity

| File in `code/metaqa/` | SHA256 |
| --- | --- |
| `run_metaqa_hyperparameter_sensitivity.py` | `ceb67f983e8e88cbbea9d10593513fa89e1c95354aebf81158f3ffd4c94d8ba1` |
| `run_metaqa_mixed_qtype_fixed3_hopstop.py` | `0dd0eb4526fe4a48a7d4c38c8bab8e64d854af01c113517d98137532f51292b8` |
| `run_metaqa_our_adaptive_snr_kg.py` | `2ad3065ee5d909f719d6cf605d22f1b8d715fc0488ab51d54eb2e63e4cb2faf3` |
| `inputs.py` | `693698a03d940a68f482ff98af6f4d82611f3b5b64414baa16c43df504434600` |

The archived files retain their original machine-local path defaults to preserve
their hashes. These defaults are not portable. The launchers below explicitly
override every input/output path; do not rely on the archived path defaults.

## Public data and original question order

Obtain MetaQA from its original public distribution yourself. No benchmark
corpus, prepared questions, generated predictions, or graph data are added by
this restore. Arrange the required test files as follows:

```text
metaqa/
  kg/kb.txt
  1-hop/vanilla/qa_test.txt
  1-hop/qa_test_qtype.txt
  2-hop/vanilla/qa_test.txt
  2-hop/qa_test_qtype.txt
  3-hop/vanilla/qa_test.txt
  3-hop/qa_test_qtype.txt
```

From the repository root, prepare the mixed file with Python 3.10 or newer:

```bash
python3 scripts/prepare_metaqa_mixed.py \
  --data-root /path/to/metaqa \
  --output /path/to/metaqa/mixed_test_all.json
```

The helper calls the unchanged `inputs.load_mixed`; it does not implement a
second interleaving algorithm. The loader checks the original per-hop test
counts of 9,947 / 14,872 / 14,274, then interleaves them in the original 1/2/3-hop
round-robin order. There are 39,093 source questions. Evaluation excludes the
first 100 questions and uses all 38,993 remaining questions. This is not a
200-question subset. The preparation helper refuses to replace an existing JSON
unless `--overwrite` is explicitly supplied.

This archived mechanism benchmark uses supplied `qtype` paths to expose typed
frontiers and evaluates target-type answer sets. It is not an end-to-end text
retriever. Question answers are used for evaluation, not to tune the launchers.

## Frozen original default

```bash
METAQA_DATA_ROOT=/path/to/metaqa \
METAQA_MIXED_FILE=/path/to/metaqa/mixed_test_all.json \
OUT=/path/to/results/metaqa_original \
bash scripts/run_metaqa_original.sh
```

`PYTHON` can select an interpreter. Both shell launchers find the repository
relative to their own location, so they can be invoked from any working
directory. They accept `--help` without requiring benchmark files.

The default launcher executes the unchanged
`run_metaqa_hyperparameter_sensitivity.py` with exactly one configuration:

```text
tau=0.05, delta=0.95, patience=2, utility_lambda=0.20
max_hops=3, min_hops_before_stop=1, skip=100
```

It also explicitly pins the corresponding `default_tau`, `default_delta`, and
`default_patience` values. It does not impose a question limit. MetaQA retrieval
and evaluation require only the Python standard library and make no LLM/API
calls.

For the original 75-configuration grid:

```bash
METAQA_DATA_ROOT=/path/to/metaqa \
METAQA_MIXED_FILE=/path/to/metaqa/mixed_test_all.json \
OUT=/path/to/results/metaqa_sensitivity_original \
bash scripts/run_metaqa_sensitivity_original.sh
```

The grid is `tau={0.02,0.05,0.10,0.20,0.35}`,
`delta={0.50,0.65,0.80,0.95,0.99}`, and `patience={1,2,3}`. All other frozen
default settings above remain unchanged.

## Implementation details that must not be rewritten

The original MetaQA signal is not an equal-weight mean:

```text
signal = clip01(0.40 * relation_overlap + 0.20 * novelty
                + 0.20 * concentration + 0.20 / sqrt(hop))
cost = 0.55 * log1p(edge_count) / log1p(50)
       + 0.45 * log1p(candidate_node_count) / log1p(50)
noise = max(1 - signal, 0) + 0.25 * redundancy + cost
snr = signal / max(noise, eps)
```

The original low-density decision includes the signed-utility guard
`signal - 0.20 * noise < 0`, alongside the density floor and relative-drop test.
The skip count is cumulative: retained frontiers do not reset it. Novelty is
computed against nodes from retained prior frontiers. The mass normalization
uses the fixed `log1p(50)` constants; the first 100 questions are excluded from
evaluation, not used to estimate a replacement mass maximum by this runner.

Do not silently remove the guard or replace the weighted signal to match a later
description; that would be a different implementation and would no longer match
the preserved source hashes.

`run_metaqa_mixed_qtype_fixed3_hopstop.py` and
`run_metaqa_our_adaptive_snr_kg.py` are necessary historical dependencies. Their
standalone commands and defaults must not be mistaken for the restored paper
entrypoint. In particular, the mixed-qtype file's older `--method hop_stop`
branch is a stop-only policy with different counter and admission behavior; it
cannot replace the cumulative retain/skip implementation in the sensitivity
entrypoint.
