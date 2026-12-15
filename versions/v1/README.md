# AdaptiveAEC: Anonymous Supplementary Code

This directory is a minimal, anonymous support artifact for the accompanying
AAAI submission. It exposes the method equations as executable code and
provides clean entrypoints for the MetaQA mechanism study and the fixed-hop
GraphRAG interface.

The artifact intentionally excludes author identities, private infrastructure,
API credentials, absolute development paths, generated predictions, logs,
graph workspaces, and copied benchmark corpora.

## Contents

```text
adaptiveaec/
  controller.py          # backbone-independent retain--skip--stop logic
  features.py            # LLM GraphRAG and MetaQA observable statistics
experiments/
  metaqa/
    run_metaqa.py        # fixed-hop and AdaptiveAEC evaluation
    run_sensitivity.py   # 5 x 5 x 3 parameter grid
  fixed_hop_graphrag/
    run_graphrag.py      # fixed and AdaptiveAEC retrieval over a built graph
    eval_hotpotqa.py     # lexical EM/F1 helper
scripts/                 # reviewer-facing launch commands
examples/                # synthetic workspace and deterministic trace
tests/                   # controller invariants
docs/                    # data interface and anonymization notes
```

## Method implemented here

For each exposed frontier, the backbone adapter produces normalized signal
`S_h` and noise `N_h`. The controller computes

```text
rho_h = S_h / (N_h + epsilon)
```

and marks the frontier low density when `rho_h < tau` or its relative drop from
the best previously observed density exceeds `delta`. A high-density frontier
is retained; a low-density frontier is skipped while later frontiers remain
reachable. Expansion stops when the cumulative number of skipped frontiers
reaches `skip_budget`, the backbone has no next frontier, or the maximum hop is
reached. Retained frontiers do not reset the cumulative skip count.

The implementation has only the three reported hyperparameters:

- `tau`: density floor;
- `delta`: tolerated relative drop;
- `skip_budget`: cumulative number of low-density frontiers tolerated.

There is no answer-derived feature, gold-path input, true-hop input, learned
controller parameter, or additional signed-utility guard.

## Quick verification

Python 3.10 or newer is sufficient:

```bash
bash scripts/run_smoke_test.sh
```

This command runs unit tests, prints a deterministic
`retain -> skip -> retain -> skip/stop` trace, and executes retrieval-only
AdaptiveAEC on a tiny synthetic graph workspace.

## MetaQA

Obtain MetaQA from its public source. The runner expects:

- `kb.txt` with one `subject|relation|object` triple per line;
- a mixed-hop JSON list with `question`, `qtype`, `answer`, and either
  `topic_entity` or a bracketed topic entity in the question.

Run the paper configuration:

```bash
METAQA_KB=/path/to/kb.txt \
METAQA_QUESTIONS=/path/to/mixed_test.json \
bash scripts/run_metaqa.sh
```

Defaults are `h_max=3`, `(tau, delta, skip_budget)=(0.05, 0.95, 2)`, and a
100-question label-free setup prefix. The setup prefix is used only to obtain
the frontier-mass normalization maximum and is excluded from evaluation.

Run the 75-configuration grid:

```bash
METAQA_KB=/path/to/kb.txt \
METAQA_QUESTIONS=/path/to/mixed_test.json \
bash scripts/run_metaqa_sensitivity.sh
```

## Fixed-hop GraphRAG

The GraphRAG runner consumes a prebuilt workspace rather than rebuilding an
index. This keeps the artifact focused on the proposed evidence-admission
layer. The required files are:

```text
vdb_entities.json
vdb_relationships.json
kv_store_text_chunks.json
```

Retrieval-only AdaptiveAEC:

```bash
WORKSPACE=/path/to/workspace \
QUESTIONS=/path/to/questions.json \
SOURCE=Medical \
bash scripts/run_adaptiveaec_graphrag.sh
```

The corresponding fixed-hop control is:

```bash
WORKSPACE=/path/to/workspace \
QUESTIONS=/path/to/questions.json \
SOURCE=Medical \
bash scripts/run_fixed_hop_graphrag.sh
```

Both modes use the same seed selection, graph expansion operator, relation
order, and final relation/chunk packer. AdaptiveAEC controls only complete
hop-frontier admission and continuation.

For optional generation through an OpenAI-compatible endpoint, set
`NO_LLM=0`, `OPENAI_API_KEY`, `OPENAI_BASE_URL`, and `LLM_MODEL`. Credentials
are read only at runtime and are never written to the run configuration.

## Evaluation

`eval_hotpotqa.py` provides the standard lexical HotpotQA EM/F1 calculation:

```bash
python3 experiments/fixed_hop_graphrag/eval_hotpotqa.py \
  --data_file results/predictions.json \
  --output_file results/hotpotqa_metrics.json
```

GraphRAG-Bench answer correctness should be computed with the official
benchmark evaluator. It is not copied into this minimal artifact.

## Reproducibility boundary

The artifact makes the controller, feature maps, graph-workspace adapter,
retrieval traces, and launch parameters inspectable and runnable. Full
end-to-end benchmark reproduction additionally requires the public datasets
and graph workspaces built by the corresponding backbone. See
`docs/DATA_INTERFACES.md`.
