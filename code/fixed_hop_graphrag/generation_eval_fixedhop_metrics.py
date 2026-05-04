import asyncio
import argparse
import copy
import json
import numpy as np
import os
import random
import tempfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable, Dict, List, Tuple, Any
from langchain_core.language_models import BaseLanguageModel
from langchain_core.embeddings import Embeddings
from datasets import Dataset
from langchain_openai import ChatOpenAI
from langchain_community.embeddings import HuggingFaceBgeEmbeddings
from Evaluation.metrics import compute_answer_correctness, compute_coverage_score, compute_faithfulness_score, compute_rouge_score
from langchain_ollama import OllamaEmbeddings
from Evaluation.llm import OllamaClient, OllamaWrapper

SEED = 42


def utc_timestamp() -> str:
    return datetime.now(timezone.utc).isoformat()


def atomic_write_json(path: Path, payload: Dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(
        prefix=f"{path.name}.",
        suffix=".tmp",
        dir=path.parent,
    )
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            json.dump(payload, f, indent=2, ensure_ascii=False)
        tmp_path.replace(path)
    finally:
        if tmp_path.exists():
            tmp_path.unlink()


def load_existing_results(path: str | None) -> Dict[str, Any]:
    if not path:
        return {}
    output_path = Path(path)
    if not output_path.exists():
        return {}
    with output_path.open("r", encoding="utf-8") as f:
        data = json.load(f)
    return data if isinstance(data, dict) else {}


def resolve_local_embedding_model(model_name: str) -> str:
    if "/" not in model_name:
        return model_name

    cache_root = Path.home() / ".cache" / "huggingface" / "hub"
    org, repo = model_name.split("/", 1)
    refs_main = cache_root / f"models--{org}--{repo}" / "refs" / "main"
    if not refs_main.exists():
        return model_name

    snapshot_id = refs_main.read_text(encoding="utf-8").strip()
    if not snapshot_id:
        return model_name

    snapshot_path = cache_root / f"models--{org}--{repo}" / "snapshots" / snapshot_id
    return str(snapshot_path) if snapshot_path.exists() else model_name


def metric_is_valid(score: Any) -> bool:
    return isinstance(score, (int, float)) and not np.isnan(score)


def build_section_snapshot(
    metrics: List[str],
    total_samples: int,
    successful_entries: List[Dict[str, Any]],
    resumed_count: int,
) -> Dict[str, Any]:
    metric_scores: Dict[str, List[float]] = {metric: [] for metric in metrics}
    for entry in successful_entries:
        entry_metrics = entry.get("metrics", {})
        if not isinstance(entry_metrics, dict):
            continue
        for metric, score in entry_metrics.items():
            if metric in metric_scores and metric_is_valid(score):
                metric_scores[metric].append(float(score))

    average_scores = {
        metric: (float(np.nanmean(scores)) if scores else None)
        for metric, scores in metric_scores.items()
    }
    successful_count = len(successful_entries)
    return {
        "average_scores": average_scores,
        "count": total_samples,
        "successful_count": successful_count,
        "completed_count": successful_count,
        "remaining_count": max(total_samples - successful_count, 0),
        "resumed_count": resumed_count,
        "detailed": successful_entries,
    }


def save_progress_snapshot(
    output_file: str,
    all_results: Dict[str, Any],
    query_metrics_file: str | None,
    *,
    status: str,
    data_file: str,
    current_question_type: str | None = None,
) -> None:
    snapshot = copy.deepcopy(all_results)
    add_official_benchmark_summary(snapshot, query_metrics_file)
    snapshot["_meta"] = {
        "status": status,
        "resume_capable": True,
        "data_file": data_file,
        "current_question_type": current_question_type,
        "updated_at": utc_timestamp(),
    }
    atomic_write_json(Path(output_file), snapshot)

async def evaluate_dataset(
    dataset: Dataset,
    metrics: List[str],
    llm: Any,
    embeddings: Embeddings,
    max_concurrent: int = 3,  # Limit concurrent evaluations
    sample_timeout: int = 900,
    sample_retries: int = 5,
    retry_base_sleep: float = 5.0,
    detailed_output: bool = False,
    existing_entries: List[Dict[str, Any]] | None = None,
    progress_callback: Callable[[Dict[str, Any]], None] | None = None,
) -> Dict[str, Any]:
    """Evaluate the metric scores on the entire dataset."""
    ids = dataset["id"]
    questions = dataset["question"]
    answers = dataset["answer"]
    contexts_list = dataset["contexts"]
    ground_truths = dataset["ground_truth"]
    
    total_samples = len(questions)
    print(f"\nStarting evaluation of {total_samples} samples...", flush=True)

    successful_entries: List[Dict[str, Any]] = []
    completed_ids = set()
    if existing_entries:
        for entry in existing_entries:
            if not isinstance(entry, dict):
                continue
            sample_id = entry.get("id")
            entry_metrics = entry.get("metrics", {})
            if sample_id is None or not isinstance(entry_metrics, dict):
                continue
            successful_entries.append(entry)
            completed_ids.add(sample_id)

    resumed_count = len(successful_entries)
    if resumed_count:
        print(
            f"♻️ Resuming from checkpoint with {resumed_count}/{total_samples} successful samples already saved.",
            flush=True,
        )
        if progress_callback:
            progress_callback(
                build_section_snapshot(
                    metrics=metrics,
                    total_samples=total_samples,
                    successful_entries=successful_entries,
                    resumed_count=resumed_count,
                )
            )
    
    semaphore = asyncio.Semaphore(max_concurrent)
    
    async def evaluate_with_semaphore(i):
        async with semaphore:
            last_error = None
            for attempt in range(sample_retries + 1):
                try:
                    sample_metrics = await asyncio.wait_for(
                        evaluate_sample(
                            question=questions[i],
                            answer=answers[i],
                            contexts=contexts_list[i],
                            ground_truth=ground_truths[i],
                            metrics=metrics,
                            llm=llm,
                            embeddings=embeddings
                        ),
                        timeout=sample_timeout,
                    )
                    break
                except Exception as e:
                    last_error = e
                    if attempt >= sample_retries:
                        raise
                    sleep_seconds = retry_base_sleep * (2 ** attempt) + random.uniform(0, retry_base_sleep)
                    print(
                        f"⚠️ Sample {i + 1} failed on attempt {attempt + 1}/{sample_retries + 1}: {e}. "
                        f"Retrying in {sleep_seconds:.1f}s",
                        flush=True,
                    )
                    await asyncio.sleep(sleep_seconds)
            else:
                raise last_error or RuntimeError("Sample evaluation failed")
            sample_entry = {
                "id": ids[i],
                "metrics": sample_metrics,
            }
            if detailed_output:
                sample_entry.update({
                    "question": questions[i],
                    "ground_truth": ground_truths[i],
                    "generated_answer": answers[i],
                    "contexts": contexts_list[i],
                })
            return sample_entry

    pending_indices = [i for i, sample_id in enumerate(ids) if sample_id not in completed_ids]
    tasks = [evaluate_with_semaphore(i) for i in pending_indices]

    completed = len(successful_entries)

    for future in asyncio.as_completed(tasks):
        try:
            result = await future
            successful_entries.append(result)
            completed += 1
            print(f"✅ Completed sample {completed}/{total_samples} - {(completed/total_samples)*100:.1f}%", flush=True)
            if progress_callback:
                progress_callback(
                    build_section_snapshot(
                        metrics=metrics,
                        total_samples=total_samples,
                        successful_entries=successful_entries,
                        resumed_count=resumed_count,
                    )
                )
        except Exception as e:
            print(f"❌ Sample failed: {e}", flush=True)

    return build_section_snapshot(
        metrics=metrics,
        total_samples=total_samples,
        successful_entries=successful_entries,
        resumed_count=resumed_count,
    )


def add_official_benchmark_summary(all_results: Dict[str, Any], query_metrics_file: str | None) -> None:
    weighted_scores = []
    total_count = 0
    for result in all_results.values():
        if not isinstance(result, dict):
            continue
        scores = result.get("average_scores", {})
        count = result.get("count", 0)
        successful_count = result.get("successful_count", count)
        score = scores.get("answer_correctness")
        if isinstance(score, (int, float)) and not np.isnan(score):
            weighted_scores.append(score * successful_count)
            total_count += successful_count

    query_summary = {}
    if query_metrics_file:
        metrics_path = Path(query_metrics_file)
        if metrics_path.exists():
            with metrics_path.open("r", encoding="utf-8") as f:
                loaded_query_metrics = json.load(f)
            if isinstance(loaded_query_metrics, dict):
                query_summary = loaded_query_metrics.get("summary", {})
            elif isinstance(loaded_query_metrics, list):
                rows = loaded_query_metrics
                def avg_field(*names):
                    vals = []
                    for row in rows:
                        if not isinstance(row, dict):
                            continue
                        for name in names:
                            if name in row and row.get(name) is not None:
                                try:
                                    vals.append(float(row.get(name)))
                                except (TypeError, ValueError):
                                    pass
                                break
                    return sum(vals) / len(vals) if vals else None
                query_summary = {
                    "tokens": avg_field("full_context_tokens", "context_tokens", "total_context_tokens"),
                    "latency": avg_field("retrieval_latency_seconds", "retrieval_latency"),
                    "avg_expansion": None,
                    "fixedhop_total_samples": len(rows),
                    "fixedhop_chunk_tokens": avg_field("chunk_context_tokens", "chunk_only_tokens"),
                    "fixedhop_avg_chunks": avg_field("num_chunks", "retrieved_chunks", "selected_chunks"),
                    "fixedhop_avg_relations": avg_field("num_relations", "selected_relations"),
                    "fixedhop_avg_entities": avg_field("num_entities", "selected_entities"),
                    "fixedhop_generation_latency": avg_field("generation_latency_seconds", "generation_latency"),
                    "fixedhop_total_latency": avg_field("total_latency_seconds", "total_latency"),
                }

    all_results["benchmark_summary"] = {
        "accuracy": (sum(weighted_scores) / total_count) if total_count else None,
        "tokens": query_summary.get("tokens"),
        "latency": query_summary.get("latency"),
        "avg_expansion": query_summary.get("avg_expansion"),
        "evaluated_samples": total_count,
        "metric_definitions": {
            "accuracy": "Official GraphRAG-Bench generation Accuracy: answer_correctness from Evaluation.metrics.compute_answer_correctness.",
            "tokens": "Average retrieved context tokens from the inference metrics file.",
            "latency": "Average retrieval latency in seconds from the inference metrics file, excluding answer generation when retrieval_latency_seconds is available.",
            "avg_expansion": "Average retrieved-context tokens divided by ground-truth evidence tokens from the inference metrics file.",
        },
    }

async def evaluate_sample(
    question: str,
    answer: str,
    contexts: List[str],
    ground_truth: str,
    metrics: List[str],
    llm: Any,
    embeddings: Embeddings
) -> Dict[str, float]:
    """Evaluate the metric scores for a single sample."""
    results = {}
    
    tasks = {}
    if "rouge_score" in metrics:
        tasks["rouge_score"] = compute_rouge_score(answer, ground_truth)
    
    if "answer_correctness" in metrics:
        tasks["answer_correctness"] = compute_answer_correctness(
            question, answer, ground_truth, llm, embeddings
        )
    
    if "coverage_score" in metrics:
        tasks["coverage_score"] = compute_coverage_score(
            question, ground_truth, answer, llm
        )
    
    if "faithfulness" in metrics:
        tasks["faithfulness"] = compute_faithfulness_score(
            question, answer, contexts, llm
        )
    
    task_results = await asyncio.gather(*tasks.values())
    
    for i, metric in enumerate(tasks.keys()):
        results[metric] = task_results[i]
    
    return results

async def main(args: argparse.Namespace):
    """Main evaluation function that accepts command-line arguments."""
    if args.mode == "API":
    # Check if the API key is set

        if not os.getenv("LLM_API_KEY"):
            raise ValueError("LLM_API_KEY environment variable is not set")
    
        # Initialize the model
        # Wrap API key in SecretStr to satisfy type hints
        from pydantic import SecretStr
        api_key = os.getenv("LLM_API_KEY")
        if not api_key:
            raise ValueError("LLM_API_KEY environment variable is not set")
        llm = ChatOpenAI(
            model=args.model,
            base_url=args.base_url,
            api_key=SecretStr(api_key),
            temperature=0.0,
            max_retries=3,
            timeout=args.request_timeout,
            extra_body={"enable_thinking": False} if args.disable_thinking else None,
            model_kwargs={
                "top_p": 1,
                "seed": SEED,
                "presence_penalty": 0,
                "frequency_penalty": 0
            }
        )
        
        # Initialize the embedding model
        embedding_model_name = resolve_local_embedding_model(args.embedding_model)
        embedding = HuggingFaceBgeEmbeddings(
            model_name=embedding_model_name,
            model_kwargs={"local_files_only": True},
        )
    
    elif args.mode == "ollama":
        ollama_client = OllamaClient(base_url=args.base_url)
        llm = OllamaWrapper(
            ollama_client,
            args.model,
            default_options={
                "temperature": 0.0,
                "top_p": 1,
                "num_ctx": 32768,
                "seed": SEED
            }
        )
        embedding = OllamaEmbeddings(
            model=args.embedding_model,
            base_url=args.base_url
        )
    
    else:
        raise ValueError(f"Invalid mode: {args.mode}")

    # Load evaluation data
    print(f"Loading evaluation data from {args.data_file}...", flush=True)
    with open(args.data_file, 'r') as f:
        file_data = json.load(f)  # Now a list of question items
    
    # Define the evaluation metrics for each question type
    metric_config = {
        'Fact Retrieval': ["rouge_score", "answer_correctness"],
        'Complex Reasoning': ["rouge_score", "answer_correctness"],
        'Contextual Summarize': ["answer_correctness", "coverage_score"],
        'Creative Generation': ["answer_correctness", "coverage_score", "faithfulness"]
    }
    
    # Group data by question type
    grouped_data = {}
    for item in file_data:
        q_type = item.get("question_type", "Uncategorized")
        if q_type not in grouped_data:
            grouped_data[q_type] = []
        grouped_data[q_type].append(item)
    
    existing_output = load_existing_results(args.output_file)
    all_results: Dict[str, Any] = {
        key: value
        for key, value in existing_output.items()
        if key not in {"_meta", "benchmark_summary"} and isinstance(value, dict)
    }
    
    # Evaluate each found question type (only those in metric_config)
    for question_type in list(grouped_data.keys()):
        # Skip types not defined in metric_config
        if question_type not in metric_config:
            print(f"Skipping undefined question type: {question_type}", flush=True)
            continue
            
        print(f"\n{'='*50}", flush=True)
        print(f"Evaluating question type: {question_type}", flush=True)
        print(f"{'='*50}", flush=True)
        
        # Prepare data from grouped items
        group_items = grouped_data[question_type]
        ids = [item['id'] for item in group_items]
        questions = [item['question'] for item in group_items]
        ground_truths = [item['ground_truth'] for item in group_items]
        answers = [item['generated_answer'] for item in group_items]
        contexts = [item['context'] for item in group_items]
        
        # Create dataset
        data = {
            "id": ids,
            "question": questions,
            "answer": answers,
            "contexts": contexts,
            "ground_truth": ground_truths
        }
        dataset = Dataset.from_dict(data)

        # If sample
        if args.num_samples:
            dataset = dataset.select([i for i in list(range(args.num_samples))])

        existing_section = existing_output.get(question_type, {})
        existing_entries = existing_section.get("detailed", []) if isinstance(existing_section, dict) else []
        if not isinstance(existing_entries, list):
            existing_entries = []

        def on_progress(section_snapshot: Dict[str, Any]) -> None:
            all_results[question_type] = section_snapshot
            if args.output_file:
                save_progress_snapshot(
                    output_file=args.output_file,
                    all_results=all_results,
                    query_metrics_file=args.query_metrics_file,
                    status="running",
                    data_file=args.data_file,
                    current_question_type=question_type,
                )

        # Perform evaluation
        results = await evaluate_dataset(
            dataset=dataset,
            metrics=metric_config[question_type],
            llm=llm, 
            embeddings=embedding,
            max_concurrent=args.max_concurrent,
            sample_timeout=args.sample_timeout,
            sample_retries=args.sample_retries,
            retry_base_sleep=args.retry_base_sleep,
            detailed_output=args.detailed_output,
            existing_entries=existing_entries,
            progress_callback=on_progress,
        )
        
        all_results[question_type] = results
        print(f"\nResults for {question_type}:", flush=True)
        for metric, score in results["average_scores"].items():
            print(f"  {metric}: {score:.4f}" if isinstance(score, (int, float)) else f"  {metric}: {score}", flush=True)
        if args.output_file:
            save_progress_snapshot(
                output_file=args.output_file,
                all_results=all_results,
                query_metrics_file=args.query_metrics_file,
                status="running",
                data_file=args.data_file,
                current_question_type=question_type,
            )
    
    add_official_benchmark_summary(all_results, args.query_metrics_file)
    print("\nOfficial benchmark summary:", flush=True)
    for metric in ["accuracy", "tokens", "latency", "avg_expansion"]:
        score = all_results["benchmark_summary"].get(metric)
        print(f"  {metric}: {score:.4f}" if isinstance(score, (int, float)) else f"  {metric}: {score}", flush=True)
    
    # Save final results
    if args.output_file:
        print(f"\nSaving results to {args.output_file}...", flush=True)
        save_progress_snapshot(
            output_file=args.output_file,
            all_results=all_results,
            query_metrics_file=args.query_metrics_file,
            status="completed",
            data_file=args.data_file,
            current_question_type=None,
        )
    await llm.close() if args.mode == "ollama" else None
    print('\nEvaluation complete.', flush=True)

if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Evaluate RAG performance using various metrics",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter
    )
    
    parser.add_argument(
        "--mode", 
        required=True,
        choices=["API", "ollama"],
        type=str,
        default="API",
        help="Use API or ollama for LLM"
    )

    parser.add_argument(
        "--model", 
        type=str,
        default="gpt-4o-mini",
        help="OpenAI model to use for evaluation"
    )
    
    parser.add_argument(
        "--base_url", 
        type=str,
        default="https://api.openai.com/v1",
        help="Base URL for the OpenAI API"
    )
    
    parser.add_argument(
        "--embedding_model", 
        type=str,
        default="BAAI/bge-large-en-v1.5",
        help="HuggingFace model for embeddings"
    )
    
    parser.add_argument(
        "--data_file", 
        type=str,
        required=True,
        help="Path to JSON file containing evaluation data"
    )
    
    parser.add_argument(
        "--output_file", 
        type=str,
        default="evaluation_results.json",
        help="Path to save evaluation results"
    )
    
    parser.add_argument(
        "--num_samples",
        type=int,
        default=None,
        help="Number of samples to use for evaluation"
    )

    parser.add_argument(
        "--max_concurrent",
        type=int,
        default=3,
        help="Maximum concurrent evaluation samples"
    )

    parser.add_argument(
        "--sample_timeout",
        type=int,
        default=900,
        help="Maximum seconds allowed for each evaluation sample"
    )

    parser.add_argument(
        "--request_timeout",
        type=int,
        default=180,
        help="Maximum seconds allowed for each LLM request"
    )

    parser.add_argument(
        "--sample_retries",
        type=int,
        default=5,
        help="Number of times to retry a failed evaluation sample"
    )

    parser.add_argument(
        "--retry_base_sleep",
        type=float,
        default=5.0,
        help="Base seconds for exponential backoff between sample retries"
    )

    parser.add_argument(
        "--query_metrics_file",
        type=str,
        default=None,
        help="Optional inference metrics JSON file used to add Tokens/Latency/Avg Expansion to the final benchmark summary"
    )

    parser.add_argument(
        "--disable_thinking",
        action="store_true",
        help="Pass extra_body.enable_thinking=false to OpenAI-compatible Qwen APIs"
    )

    parser.add_argument(
        "--detailed_output",
        action="store_true",
        help="Whether to include detailed output"
    )
    
    args = parser.parse_args()
    
    asyncio.run(main(args))
