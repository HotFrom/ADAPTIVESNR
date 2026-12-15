# Recovered original implementation: source and restoration record

## Authoritative source, not a reconstruction

The original executable files are fixed by the SHA256 ledger in
`original_sources.json`. Check them with
`python3 scripts/verify_original_sources.py` from a Python 3.10+ environment.

Before this update, public commit `c732b7c` already contained the correct LLM
runner (`5ccb1ec1...`) and its two correct evaluator entrypoints (`7693367d...`
and `3cc954ef...`). These three files have not been edited by this update.
They match the recovered anonymous review artifact, including the shared fixed
and adaptive branches, ranking, packer, prompt, and original error handling.

The original MetaQA implementation is restored from the three scientific files
recorded in the historical original-row reproduction manifest. Its input loader
also retains its recorded hash. Eleven imported evaluator helpers match both
the original project tree and two retained historical vendor snapshots; see
`EVALUATION_ORIGINAL.md` for those independent source comparisons.

The equation-only minimal support package is not substituted for these files.
The LLM and MetaQA implementations have different historical feature maps; this
release does not force both into a newly written generic controller.

## What changed in this update

- Added the three missing original MetaQA scientific files and original input
  loader, without changing their bytes or historical defaults.
- Added the original `Evaluation.metrics` and `Evaluation.llm` dependency files,
  without changing scoring, prompts, normalization, or aggregation.
- Added portable outer launchers that explicitly choose the original entrypoint
  and parameters; they do not implement a second scorer, graph traversal,
  packer, answer prompt, or evaluation metric.
- Preserved legacy shell entrypoints and corrected their working-directory
  handling. The compact 8/8/4-cap variant remains distinct from the ordinary
  profile, and its generation behavior is documented explicitly.
- Corrected cumulative-skip, legacy unused-parameter, output-filename, and
  multi-graph routing descriptions in the documentation.
- Added source hashes and standard-library offline regression tests.

The only new `Evaluation/__init__.py` content is a package namespace marker.
The source verification script, tests, shell wrappers, dependency list, and
documentation are release plumbing, not recovered scientific source.

## Original operating profiles

### LLM GraphRAG

The original shared entrypoint uses `--mode fixed --fixed_hops 1/2/4/6` for
fixed-depth controls and `--mode adaptive_snr` for the controller. The explicit
adaptive launch profile is `H=6, tau=.35, delta=.65, patience=2, min_steps=0`.
Raw parser defaults differ; do not omit these settings when using that profile.

The recovered hop score uses weights `.65/.20/.15` for relation, next-frontier,
and chunk-query signals. The original `snr_state` mixes hop score and novelty
with `.75/.25` and noise terms with `.65/.35`. Novelty is Jaccard against the
union of terms retained so far. The active hop controller uses cumulative skips,
not consecutive-skips-with-reset. All weights, history behavior, fallback
behavior, graph order, packing, and prompts are preserved in the original file.

### MetaQA

The restored 38,993-question paper-row entrypoint is the original sensitivity
runner with one configuration: `tau=.05, delta=.95, patience=2, H=3,
utility_lambda=.20, min_hops_before_stop=1, skip=100`.
Its weighted signal, fixed `log1p(50)` mass normalization, and `.20` signed-utility
guard are retained. The older `hop_stop` standalone command is not this method;
its module is retained as a dependency, not exposed as the default paper-row
launcher. See `METAQA_ORIGINAL.md` for the exact input ordering and command.

## Existing numerical provenance

A [recorded full original-row reproduction](metaqa_original_reproduction_check_20261028.json) evaluated 38,993 MetaQA questions
with zero failures. The nine values below matched the archived reference to
less than `1e-10` before rounding:

| Metric | Recorded paper-scale value |
| --- | ---: |
| Exact match | 60.62 |
| Precision | 88.33 |
| Recall | 99.51 |
| F1 | 91.93 |
| Mean predicted answers | 8.02 |
| Mean accepted hops | 2.57 |
| Mean scanned edges | 1958.26 |
| Mean accepted edges | 48.19 |
| Mean context nodes | 42.37 |

These are historical verification results, not a new experiment performed for
this release update. The original three MetaQA source hashes and input-loader
hash in the ledger are the hashes recorded by that reproduction. No new answer
generation, full benchmark evaluation, graph rebuilding, or provider call is
part of this restoration.

## Verification limits and preserved behavior

Offline tests exercise byte identity, artificial graph traversal, shared
packers/prompts, cumulative skips, original fallbacks, and lexical evaluation.
They are not quality or generalization experiments. Full LLM-based evaluation
still needs an external provider and a locally available embedding model.
No complete historical Python dependency lock was recovered, so the optional
requirements are not presented as a frozen runtime environment.

The unchanged runner's `--source` flag does not route between graphs or filter
questions. A book-level/per-question workspace must be paired with its own
questions outside the original runner. Resume uses original IDs; do not reuse
caches across changed inputs or silently deduplicate IDs across books.

Original command-line credential serialization and API-error behavior are not
silently patched. Use environment-variable credentials or external key files,
and keep all result/configuration artifacts outside version control.
