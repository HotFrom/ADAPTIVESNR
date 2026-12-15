"""Offline regression tests for the recovered historical implementation.

All graph/question data below are artificial. These tests check source identity,
entrypoints, and control/packing contracts; they are not answer-quality experiments.
No real provider, benchmark question, or model download is used.
"""

from __future__ import annotations

import argparse
from contextlib import redirect_stdout
import hashlib
import importlib.util
import io
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest import mock


ROOT = Path(__file__).resolve().parents[1]
LLM_DIR = ROOT / "code" / "fixed_hop_graphrag"
METAQA_DIR = ROOT / "code" / "metaqa"
ORIGINAL_HASHES = {
    "run_fixed_hop_graphrag.py": "5ccb1ec10b554c99655adfb26bf6579f073a917427a43d205d2e07b98a783fc7",
    "generation_eval_fixedhop_metrics.py": "7693367d4fd9fb133d93b399c9c5100964694578659d4f1f32f67ce4ca13970b",
    "eval_hotpotqa_em_f1.py": "3cc954ef8ae0ed08b16b57300de6056636be38448b4dd0bb9f25d7bc336c0260",
}
METAQA_HASHES = {
    "run_metaqa_hyperparameter_sensitivity.py": "ceb67f983e8e88cbbea9d10593513fa89e1c95354aebf81158f3ffd4c94d8ba1",
    "run_metaqa_mixed_qtype_fixed3_hopstop.py": "0dd0eb4526fe4a48a7d4c38c8bab8e64d854af01c113517d98137532f51292b8",
    "run_metaqa_our_adaptive_snr_kg.py": "2ad3065ee5d909f719d6cf605d22f1b8d715fc0488ab51d54eb2e63e4cb2faf3",
}


def load_module(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Cannot load historical module: {path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


runner = load_module("original_release_runner_under_test", LLM_DIR / "run_fixed_hop_graphrag.py")
hotpot = load_module("original_release_hotpot_under_test", LLM_DIR / "eval_hotpotqa_em_f1.py")


class SourceIdentityTests(unittest.TestCase):
    def assert_original_hash(self, filename: str) -> None:
        actual = hashlib.sha256((LLM_DIR / filename).read_bytes()).hexdigest()
        self.assertEqual(actual, ORIGINAL_HASHES[filename], filename)

    def test_llm_runner_is_byte_identical(self):
        self.assert_original_hash("run_fixed_hop_graphrag.py")

    def test_graphrag_evaluator_is_byte_identical(self):
        self.assert_original_hash("generation_eval_fixedhop_metrics.py")

    def test_hotpot_evaluator_is_byte_identical(self):
        self.assert_original_hash("eval_hotpotqa_em_f1.py")

    def test_metaqa_sources_are_byte_identical(self):
        for filename, expected in METAQA_HASHES.items():
            with self.subTest(filename=filename):
                self.assertEqual(hashlib.sha256((METAQA_DIR / filename).read_bytes()).hexdigest(), expected)

    def test_metaqa_original_help_entrypoints_are_offline(self):
        # --help exercises only imports and argument parsing, not an experiment.
        for filename in METAQA_HASHES:
            with self.subTest(filename=filename):
                result = subprocess.run(
                    [sys.executable, str(METAQA_DIR / filename), "--help"],
                    cwd=ROOT, capture_output=True, text=True, timeout=20,
                )
                self.assertEqual(result.returncode, 0, result.stderr)
                self.assertIn("usage:", result.stdout.lower())


class HotpotContractTests(unittest.TestCase):
    def test_normalization_keeps_original_article_and_punctuation_rules(self):
        self.assertEqual(hotpot.normalize_answer("  The BLUE, an apple! "), "blue apple")
        self.assertEqual(hotpot.normalize_answer(None), "")

    def test_partial_f1_preserves_token_multiplicity(self):
        f1, precision, recall = hotpot.f1_score("red red blue", "red blue green")
        self.assertAlmostEqual(f1, 2 / 3)
        self.assertAlmostEqual(precision, 2 / 3)
        self.assertAlmostEqual(recall, 2 / 3)
        self.assertEqual(hotpot.f1_score("", ""), (1.0, 1.0, 1.0))

    def test_gold_list_uses_best_original_match(self):
        self.assertEqual(hotpot.best_against_gold("The blue", ["red", "blue"]), (1.0, 1.0, 1.0, 1.0))

    @staticmethod
    def toy_rows():
        return [
            {"id": "synthetic-a", "generated_answer": "The blue", "ground_truth": "blue", "answer": "not the gold"},
            {"id": "synthetic-b", "generated_answer": "red blue", "ground_truth": "red green"},
            {"id": "synthetic-c", "generated_answer": "", "ground_truth": "gold"},
        ]

    def test_fields_denominator_and_empty_predictions_are_preserved(self):
        with tempfile.TemporaryDirectory() as temporary:
            source = Path(temporary) / "artificial_predictions.json"
            source.write_text(json.dumps(self.toy_rows()), encoding="utf-8")
            result = hotpot.eval_file(source)
        summary = result["benchmark_summary"]
        self.assertEqual(summary["evaluated_samples"], 3)
        self.assertEqual(summary["empty_predictions"], 1)
        self.assertAlmostEqual(summary["em"], 1 / 3)
        self.assertAlmostEqual(summary["f1"], 0.5)
        self.assertEqual([row["id"] for row in result["details"]], ["synthetic-a", "synthetic-b", "synthetic-c"])
        self.assertEqual(result["details"][0]["ground_truth"], "blue")

    def test_original_hotpot_cli_writes_expected_metrics(self):
        with tempfile.TemporaryDirectory() as temporary:
            source = Path(temporary) / "artificial_predictions.json"
            output = Path(temporary) / "metrics.json"
            source.write_text(json.dumps(self.toy_rows()), encoding="utf-8")
            argv = ["eval_hotpotqa_em_f1.py", "--data_file", str(source), "--output_file", str(output)]
            with mock.patch.object(sys, "argv", argv), redirect_stdout(io.StringIO()):
                hotpot.main()
            self.assertAlmostEqual(json.loads(output.read_text())["benchmark_summary"]["f1"], 0.5)


class HistoricalRetrievalContractTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)
        self.workspace = self.root / "artificial_graph"
        self.workspace.mkdir()
        names = ["Topic"] + [f"Node{index}" for index in range(1, 7)]
        entities = {"data": [
            {"entity_name": name, "content": name, "source_id": f"chunk-{max(1, index)}"}
            for index, name in enumerate(names)
        ]}
        relations = {"data": [
            {"__id__": f"edge-{index}", "src_id": names[index - 1], "tgt_id": names[index],
             "content": f"Artificial connection {index}", "source_id": f"chunk-{index}"}
            for index in range(1, 7)
        ]}
        chunks = {f"chunk-{index}": {"content": f"Artificial evidence step {index}", "tokens": 8}
                  for index in range(1, 7)}
        for filename, contents in (
            ("vdb_entities.json", entities),
            ("vdb_relationships.json", relations),
            ("kv_store_text_chunks.json", chunks),
        ):
            (self.workspace / filename).write_text(json.dumps(contents), encoding="utf-8")
        self.questions = self.root / "artificial_questions.json"
        self.questions.write_text(json.dumps([
            {"id": "synthetic-chain", "question": "Topic relation question", "answer": "artificial answer",
             "source": "Synthetic", "question_type": "Fact Retrieval"}
        ]), encoding="utf-8")
        self.store = runner.KGStore(self.workspace)
        self.store.load()
        self.question = "Topic relation question"

    @staticmethod
    def settings(mode="fixed", hops=6):
        return argparse.Namespace(
            mode=mode, seed_top_k=1, fixed_hops=hops, frontier_cap=128,
            snr_tau=0.35, snr_delta=0.65, snr_stop_patience=2, snr_min_steps=0,
            relation_scan_k=64, relation_top_k=64, chunk_scan_k=16, chunk_top_k=8,
            entity_top_k=64,
        )

    @staticmethod
    def controlled_state(low):
        return {"low": low, "rho": 0.1 if low else 1.0, "relative_drop": 0.9 if low else 0.0,
                "low_absolute": low, "low_relative": False}

    def controlled_expansion(self, decisions, patience):
        # Inject labels only in this artificial unit test to isolate skip accounting.
        # This is not a natural-frequency or answer-quality evaluation.
        with mock.patch.object(runner, "snr_state", side_effect=[self.controlled_state(low) for low in decisions]):
            return runner.build_adaptive_hop_relation_candidates(
                self.store, ["Topic"], {"Topic": 1.0}, self.question,
                max_hops=len(decisions), frontier_cap=128, tau=0.35, delta=0.65,
                patience=patience, min_steps=0,
            )

    def test_fixed_depths_expose_the_artificial_chain(self):
        for hops in (1, 2, 4, 6):
            with self.subTest(hops=hops):
                result = runner.retrieve_context(self.store, self.question, self.settings(hops=hops))
                self.assertEqual(result["expanded_hops"], hops)
                self.assertEqual(len(result["relations"]), hops)
                self.assertEqual([relation.hop for relation in result["relations"]], list(range(1, hops + 1)))

    def test_fixed_mode_does_not_invoke_the_controller(self):
        with mock.patch.object(runner, "build_adaptive_hop_relation_candidates", side_effect=AssertionError("controller invoked")):
            self.assertEqual(runner.retrieve_context(self.store, self.question, self.settings(hops=2))["expanded_hops"], 2)

    def test_both_modes_use_the_original_fixed_packers(self):
        with mock.patch.object(runner, "fixed_select_relations", wraps=runner.fixed_select_relations) as relations, \
             mock.patch.object(runner, "rank_chunk_candidates", wraps=runner.rank_chunk_candidates) as ranking, \
             mock.patch.object(runner, "fixed_select_chunks", wraps=runner.fixed_select_chunks) as chunks:
            for mode in ("fixed", "adaptive_snr"):
                runner.retrieve_context(self.store, self.question, self.settings(mode=mode))
            self.assertEqual(relations.call_count, 2)
            self.assertEqual(ranking.call_count, 2)
            self.assertEqual(chunks.call_count, 2)

    def test_identical_exposed_candidates_share_context_and_prompt(self):
        seeds, scores = runner.select_seed_entities(self.store, self.question, 1)
        candidates, stats = runner.build_fixed_hop_relation_candidates(self.store, seeds, scores, self.question, 4, 128)
        with mock.patch.object(runner, "build_fixed_hop_relation_candidates", return_value=(candidates, stats)), \
             mock.patch.object(runner, "build_adaptive_hop_relation_candidates", return_value=(candidates, stats)):
            fixed = runner.retrieve_context(self.store, self.question, self.settings(mode="fixed", hops=4))
            adaptive = runner.retrieve_context(self.store, self.question, self.settings(mode="adaptive_snr", hops=4))
        self.assertEqual([r.rid for r in fixed["relations"]], [r.rid for r in adaptive["relations"]])
        self.assertEqual([c.cid for c in fixed["chunks"]], [c.cid for c in adaptive["chunks"]])
        fixed_context = runner.build_context_text(fixed)
        adaptive_context = runner.build_context_text(adaptive)
        self.assertEqual(fixed_context, adaptive_context)
        self.assertEqual(runner.build_prompt(self.question, fixed_context[0]), runner.build_prompt(self.question, adaptive_context[0]))

    def test_prompt_text_is_the_original_concise_answer_contract(self):
        self.assertEqual(runner.build_prompt("Synthetic question?", "Synthetic context"), [
            {"role": "system", "content": "Generate direct and concise answers based strictly on the provided Knowledge Base. If the answer is unknown, respond with \"I don't know\"."},
            {"role": "user", "content": "Knowledge Base:\nSynthetic context\n\nQuestion: Synthetic question?\n\nAnswer:"},
        ])

    def test_retained_frontier_does_not_reset_cumulative_skip_count(self):
        relations, stats = self.controlled_expansion([False, True, False, True, False, False], patience=2)
        self.assertEqual(stats["expanded_hops"], 4)
        self.assertEqual(stats["accepted_hops"], 2)
        self.assertEqual([entry["low_streak"] for entry in stats["hop_trace"]], [0, 1, 1, 2])
        self.assertEqual([relation.rid for relation in relations], ["edge-1", "edge-3"])
        self.assertEqual(stats["stop_reason"], "hop_snr_patience")

    def test_patience_one_stops_on_first_artificial_skip(self):
        relations, stats = self.controlled_expansion([False, True, False, False], patience=1)
        self.assertEqual(stats["expanded_hops"], 2)
        self.assertEqual([relation.rid for relation in relations], ["edge-1"])

    def test_original_all_skipped_fallback_is_preserved(self):
        relations, stats = self.controlled_expansion([True, True, False], patience=2)
        self.assertEqual(stats["accepted_hops"], 0)
        self.assertEqual(len(relations), 1)
        self.assertTrue(stats["stop_reason"].endswith("+fallback_best_relation"))

    def invoke_original_cli(self, mode, hops):
        output = self.root / f"output-{mode}-{hops}"
        argv = [
            "run_fixed_hop_graphrag.py", "--mode", mode,
            "--workspace", str(self.workspace), "--questions", str(self.questions),
            "--output_root", str(output), "--run_name", "offline-test", "--source", "Synthetic",
            "--fixed_hops", str(hops), "--seed_top_k", "1", "--snr_tau", "0.35",
            "--snr_delta", "0.65", "--snr_stop_patience", "2", "--snr_min_steps", "0", "--no_llm",
        ]
        with mock.patch.object(sys, "argv", argv), mock.patch.dict(os.environ, {}, clear=True), \
             mock.patch.object(runner.urllib.request, "urlopen", side_effect=AssertionError("offline test attempted HTTP")) as network, \
             redirect_stdout(io.StringIO()):
            runner.main()
            network.assert_not_called()
        return output / "offline-test" / "Synthetic"

    def test_original_fixed_cli_runs_hops_1_2_4_6_without_http(self):
        for hops in (1, 2, 4, 6):
            with self.subTest(hops=hops):
                output = self.invoke_original_cli("fixed", hops)
                summary = json.loads((output / "summary.json").read_text())
                predictions = json.loads((output / "predictions_Synthetic.json").read_text())
                self.assertEqual(summary["count"], 1)
                self.assertEqual(summary["avg_expanded_hops"], hops)
                self.assertEqual(predictions[0]["generated_answer"], "")
                self.assertTrue((output / "retrieval_trace_Synthetic.json").is_file())

    def test_original_adaptive_cli_preserves_explicit_frozen_parameters(self):
        output = self.invoke_original_cli("adaptive_snr", 6)
        config = json.loads((output / "run_config.json").read_text())
        self.assertEqual((config["snr_tau"], config["snr_delta"], config["snr_stop_patience"], config["fixed_hops"], config["snr_min_steps"]), (0.35, 0.65, 2, 6, 0))
        self.assertIsNone(config["llm_api_key"])
        self.assertEqual(json.loads((output / "summary.json").read_text())["count"], 1)


class PortableLauncherContractTests(unittest.TestCase):
    """Only a temporary argv recorder is executed, never a provider/client."""

    LAUNCHERS = (
        "run_graphrag_original.sh",
        "run_adaptivesnr_h6_retrieval_only.sh",
        "run_adaptivesnr_h6_e8r8c4.sh",
        "run_fixed_hop6_retrieval_only.sh",
        "run_metaqa_original.sh",
        "run_metaqa_sensitivity_original.sh",
        "eval_graphrag_original.sh",
    )

    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.cwd = Path(temporary.name).resolve()
        self.fake_python = self.cwd / "fake-python-recorder"
        # This runtime fixture records arguments; it does not execute the script
        # passed as argv[1], import model libraries, or open a network connection.
        self.fake_python.write_text(
            f"#!{sys.executable}\n"
            "import json, os, sys\n"
            "print(json.dumps({'argv': sys.argv[1:], 'cwd': os.getcwd(), "
            "'pythonpath': os.environ.get('PYTHONPATH', '')}))\n",
            encoding="utf-8",
        )
        self.fake_python.chmod(0o700)
        self.predictions = self.cwd / "artificial predictions.json"
        self.predictions.write_text("[]", encoding="utf-8")

    def invoke(self, script, arguments=(), variables=None, inputs=True):
        environment = {
            "PATH": os.defpath,
            "PYTHON": str(self.fake_python),
            "PYTHON_BIN": str(self.fake_python),
        }
        if inputs:
            environment.update({
                "WORKSPACE": "artificial graph with spaces",
                "QUESTIONS": "artificial questions with spaces.json",
                "METAQA_DATA_ROOT": "artificial MetaQA data with spaces",
            })
        for key, value in (variables or {}).items():
            if value is None:
                environment.pop(key, None)
            else:
                environment[key] = str(value)
        return subprocess.run(
            ["bash", str(ROOT / "scripts" / script), *arguments],
            cwd=self.cwd, env=environment,
            capture_output=True, text=True, timeout=20,
        )

    def recorded(self, script, arguments=(), variables=None):
        result = self.invoke(script, arguments, variables)
        self.assertEqual(result.returncode, 0, result.stderr)
        return json.loads(result.stdout)

    def assert_option(self, arguments, option, expected):
        self.assertIn(option, arguments)
        self.assertEqual(arguments[arguments.index(option) + 1], str(expected), option)

    def test_all_launcher_help_paths_are_safe_without_inputs(self):
        for script in self.LAUNCHERS:
            with self.subTest(script=script):
                result = self.invoke(script, ["--help"], inputs=False)
                self.assertEqual(result.returncode, 0, result.stderr)
                if script == "eval_graphrag_original.sh":
                    self.assertIn("Usage:", result.stdout)
                    self.assertNotIn('"argv"', result.stdout)
                else:
                    arguments = json.loads(result.stdout)["argv"]
                    self.assertEqual(arguments[-1], "--help")

    def test_missing_required_inputs_do_not_start_python(self):
        for script in self.LAUNCHERS:
            with self.subTest(script=script):
                result = self.invoke(script, inputs=False)
                self.assertNotEqual(result.returncode, 0)
                self.assertNotIn('"argv"', result.stdout)

    def test_common_launcher_resolves_original_path_from_another_cwd(self):
        record = self.recorded("run_graphrag_original.sh")
        arguments = record["argv"]
        self.assertEqual(record["cwd"], str(self.cwd))
        self.assertEqual(arguments[0], str(LLM_DIR / "run_fixed_hop_graphrag.py"))
        self.assert_option(arguments, "--workspace", "artificial graph with spaces")
        self.assert_option(arguments, "--questions", "artificial questions with spaces.json")
        self.assertIn("--no_llm", arguments)
        for flag, value in {
            "--mode": "adaptive_snr", "--fixed_hops": 6,
            "--snr_tau": 0.35, "--snr_delta": 0.65,
            "--snr_stop_patience": 2, "--snr_min_steps": 0,
            "--seed_top_k": 8, "--frontier_cap": 128,
            "--relation_scan_k": 64, "--relation_top_k": 64,
            "--chunk_scan_k": 16, "--chunk_top_k": 8, "--entity_top_k": 64,
            "--max_answer_tokens": 512, "--llm_timeout": 120,
        }.items():
            self.assert_option(arguments, flag, value)

    def test_legacy_wrappers_preserve_modes_caps_and_generation_defaults(self):
        cases = (
            ("run_fixed_hop6_retrieval_only.sh", "fixed", True, (64, 64, 8)),
            ("run_adaptivesnr_h6_retrieval_only.sh", "adaptive_snr", True, (64, 64, 8)),
            ("run_adaptivesnr_h6_e8r8c4.sh", "adaptive_snr", False, (8, 8, 4)),
        )
        for script, mode, no_llm, caps in cases:
            with self.subTest(script=script):
                record = self.recorded(script)
                arguments = record["argv"]
                self.assertEqual(arguments[0], str(LLM_DIR / "run_fixed_hop_graphrag.py"))
                self.assertEqual(record["cwd"], str(self.cwd))
                self.assert_option(arguments, "--mode", mode)
                self.assert_option(arguments, "--fixed_hops", 6)
                self.assertEqual("--no_llm" in arguments, no_llm)
                for flag, value in zip(("--entity_top_k", "--relation_top_k", "--chunk_top_k"), caps):
                    self.assert_option(arguments, flag, value)
        retrieval = self.recorded("run_adaptivesnr_h6_e8r8c4.sh", variables={"NO_LLM": "1"})
        self.assertIn("--no_llm", retrieval["argv"])

    def test_common_endpoint_environment_priority_matches_original_runner(self):
        cases = (
            ({}, "https://dashscope.aliyuncs.com/compatible-mode/v1"),
            ({"DEEPSEEK_BASE_URL": "https://deepseek.invalid/v1"}, "https://deepseek.invalid/v1"),
            ({"OPENAI_BASE_URL": "https://openai.invalid/v1", "DEEPSEEK_BASE_URL": "https://deepseek.invalid/v1"}, "https://openai.invalid/v1"),
            ({"LLM_BASE_URL": "https://llm.invalid/v1", "OPENAI_BASE_URL": "https://openai.invalid/v1", "DEEPSEEK_BASE_URL": "https://deepseek.invalid/v1"}, "https://llm.invalid/v1"),
        )
        for variables, expected in cases:
            with self.subTest(variables=variables):
                self.assert_option(self.recorded("run_graphrag_original.sh", variables=variables)["argv"], "--llm_base_url", expected)

    def test_common_optional_controls_and_key_file_are_forwarded_explicitly(self):
        arguments = self.recorded("run_graphrag_original.sh", variables={
            "MODE": "fixed", "HOPS": "4", "NO_LLM": "0", "RESUME": "1",
            "START_INDEX": "100", "LIMIT": "7", "LLM_API_KEY_FILE": "outside-example-key-file.txt",
            "LLM_MODEL": "artificial-model", "OUT": "artificial output with spaces",
            "RUN_NAME": "artificial-run",
        })["argv"]
        self.assertNotIn("--no_llm", arguments)
        self.assertIn("--resume", arguments)
        for flag, value in {
            "--mode": "fixed", "--fixed_hops": "4", "--start_index": "100", "--limit": "7",
            "--api_key_file": "outside-example-key-file.txt", "--llm_model": "artificial-model",
            "--output_root": "artificial output with spaces", "--run_name": "artificial-run",
        }.items():
            self.assert_option(arguments, flag, value)
        self.assertNotIn("--llm_api_key", arguments)

    def test_metaqa_launchers_freeze_original_profiles_without_a_question_limit(self):
        for script, taus, deltas, patiences in (
            ("run_metaqa_original.sh", "0.05", "0.95", "2"),
            ("run_metaqa_sensitivity_original.sh", "0.02,0.05,0.10,0.20,0.35", "0.50,0.65,0.80,0.95,0.99", "1,2,3"),
        ):
            with self.subTest(script=script):
                record = self.recorded(script)
                arguments = record["argv"]
                self.assertEqual(arguments[:2], ["-u", str(METAQA_DIR / "run_metaqa_hyperparameter_sensitivity.py")])
                self.assertEqual(record["cwd"], str(self.cwd))
                for flag, value in {
                    "--data_root": "artificial MetaQA data with spaces",
                    "--mixed_file": "artificial MetaQA data with spaces/mixed_test_all.json",
                    "--taus": taus, "--deltas": deltas, "--patiences": patiences,
                    "--default_tau": "0.05", "--default_delta": "0.95", "--default_patience": "2",
                    "--utility_lambda": "0.20", "--max_hops": "3", "--min_hops_before_stop": "1", "--skip": "100",
                }.items():
                    self.assert_option(arguments, flag, value)
                self.assertNotIn("--limit", arguments)
                rejected = self.invoke(script, ["--limit", "1"])
                self.assertEqual(rejected.returncode, 2)
                self.assertNotIn('"argv"', rejected.stdout)

    def test_evaluator_launcher_uses_original_script_and_safe_argument_transport(self):
        record = self.recorded("eval_graphrag_original.sh", [str(self.predictions), "artificial eval output.json"], {
            "LLM_API_KEY": "synthetic-placeholder-not-a-credential",
            "EVAL_BASE_URL": "https://judge.invalid/v1", "PYTHONPATH": "artificial-existing-pythonpath",
        })
        arguments = record["argv"]
        self.assertEqual(arguments[0], str(LLM_DIR / "generation_eval_fixedhop_metrics.py"))
        self.assertEqual(record["cwd"], str(self.cwd))
        self.assertEqual(record["pythonpath"].split(os.pathsep), [str(ROOT), "artificial-existing-pythonpath"])
        for flag, value in {
            "--mode": "API", "--model": "deepseek-v4-flash", "--base_url": "https://judge.invalid/v1",
            "--embedding_model": "BAAI/bge-m3", "--data_file": str(self.predictions),
            "--output_file": "artificial eval output.json", "--max_concurrent": "10",
            "--sample_timeout": "900", "--request_timeout": "180", "--sample_retries": "5", "--retry_base_sleep": "5",
        }.items():
            self.assert_option(arguments, flag, value)
        self.assertIn("--disable_thinking", arguments)
        self.assertIn("--detailed_output", arguments)
        self.assertNotIn("synthetic-placeholder-not-a-credential", arguments)

    def test_evaluator_preflight_fails_without_executing_python(self):
        attempts = (
            (["does-not-exist.json", "out.json"], {}),
            ([str(self.predictions), "out.json"], {}),
            ([str(self.predictions), "out.json"], {"LLM_API_KEY": "synthetic-placeholder-not-a-credential"}),
        )
        for arguments, variables in attempts:
            with self.subTest(arguments=arguments, variables=variables):
                result = self.invoke("eval_graphrag_original.sh", arguments, variables)
                self.assertNotEqual(result.returncode, 0)
                self.assertNotIn('"argv"', result.stdout)


if __name__ == "__main__":
    unittest.main()
