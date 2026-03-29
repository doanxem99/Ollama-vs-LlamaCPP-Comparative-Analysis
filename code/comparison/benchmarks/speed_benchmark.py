"""
Speed Benchmark: Ollama vs LlamaCPP

This script measures and compares inference speed between Ollama and LlamaCPP.
Metrics collected:
1. Tokens per second (generation speed)
2. Time to first token (latency)
3. Total generation time
4. Prompt processing speed

Requirements:
- Ollama installed and running with a model
- llama-cpp-python installed with a GGUF model
- Same base model for fair comparison (e.g., llama2:7b)

Usage:
    python speed_benchmark.py --ollama-model llama2:7b --llamacpp-model /path/to/model.gguf
    python speed_benchmark.py --ollama-model llama2:7b --llamacpp-model /path/to/model.gguf --runs 5
"""

import argparse
import json
import time
import statistics
from dataclasses import dataclass, asdict
from typing import List, Optional, Dict, Any
from pathlib import Path

try:
    import ollama
    OLLAMA_AVAILABLE = True
except ImportError:
    OLLAMA_AVAILABLE = False

try:
    from llama_cpp import Llama
    LLAMACPP_AVAILABLE = True
except ImportError:
    LLAMACPP_AVAILABLE = False


@dataclass
class BenchmarkResult:
    """Single benchmark run result."""
    tool: str
    prompt_tokens: int
    completion_tokens: int
    total_time: float
    time_to_first_token: float
    tokens_per_second: float
    prompt: str


@dataclass
class BenchmarkSummary:
    """Aggregated benchmark statistics."""
    tool: str
    runs: int
    avg_tokens_per_second: float
    std_tokens_per_second: float
    avg_time_to_first_token: float
    avg_total_time: float
    min_tps: float
    max_tps: float


# Standard prompts for consistent testing
BENCHMARK_PROMPTS = [
    {
        "name": "short",
        "prompt": "What is 2+2?",
        "max_tokens": 50
    },
    {
        "name": "medium",
        "prompt": "Explain what machine learning is in simple terms.",
        "max_tokens": 150
    },
    {
        "name": "long",
        "prompt": "Write a detailed explanation of how neural networks work, including the concepts of layers, weights, biases, and activation functions.",
        "max_tokens": 300
    },
    {
        "name": "code",
        "prompt": "Write a Python function to calculate the factorial of a number recursively.",
        "max_tokens": 200
    }
]


def benchmark_ollama(
    model: str,
    prompt: str,
    max_tokens: int
) -> Optional[BenchmarkResult]:
    """
    Benchmark Ollama inference speed.

    Args:
        model: Ollama model name
        prompt: Input prompt
        max_tokens: Maximum tokens to generate

    Returns:
        BenchmarkResult or None if failed
    """
    if not OLLAMA_AVAILABLE:
        print("Ollama not available")
        return None

    try:
        start_time = time.perf_counter()
        first_token_time = None
        tokens_received = 0

        stream = ollama.generate(
            model=model,
            prompt=prompt,
            stream=True,
            options={"num_predict": max_tokens}
        )

        for chunk in stream:
            if first_token_time is None:
                first_token_time = time.perf_counter()
            tokens_received += 1

        end_time = time.perf_counter()

        total_time = end_time - start_time
        ttft = first_token_time - start_time if first_token_time else total_time
        tps = tokens_received / total_time if total_time > 0 else 0

        return BenchmarkResult(
            tool="ollama",
            prompt_tokens=len(prompt.split()),
            completion_tokens=tokens_received,
            total_time=total_time,
            time_to_first_token=ttft,
            tokens_per_second=tps,
            prompt=prompt[:50]
        )

    except Exception as e:
        print(f"Ollama benchmark error: {e}")
        return None


def benchmark_llamacpp(
    model: Llama,
    prompt: str,
    max_tokens: int
) -> Optional[BenchmarkResult]:
    """
    Benchmark LlamaCPP inference speed.

    Args:
        model: Loaded Llama model
        prompt: Input prompt
        max_tokens: Maximum tokens to generate

    Returns:
        BenchmarkResult or None if failed
    """
    try:
        start_time = time.perf_counter()
        first_token_time = None
        tokens_received = 0

        stream = model(
            prompt,
            max_tokens=max_tokens,
            stream=True
        )

        for chunk in stream:
            if first_token_time is None:
                first_token_time = time.perf_counter()
            tokens_received += 1

        end_time = time.perf_counter()

        total_time = end_time - start_time
        ttft = first_token_time - start_time if first_token_time else total_time
        tps = tokens_received / total_time if total_time > 0 else 0

        return BenchmarkResult(
            tool="llamacpp",
            prompt_tokens=len(prompt.split()),
            completion_tokens=tokens_received,
            total_time=total_time,
            time_to_first_token=ttft,
            tokens_per_second=tps,
            prompt=prompt[:50]
        )

    except Exception as e:
        print(f"LlamaCPP benchmark error: {e}")
        return None


def run_benchmark_suite(
    ollama_model: Optional[str],
    llamacpp_model: Optional[Llama],
    prompts: List[Dict],
    runs: int = 3
) -> Dict[str, List[BenchmarkResult]]:
    """
    Run complete benchmark suite.

    Args:
        ollama_model: Ollama model name
        llamacpp_model: Loaded LlamaCPP model
        prompts: List of prompt configurations
        runs: Number of runs per prompt

    Returns:
        Dictionary with results for each tool
    """
    results = {"ollama": [], "llamacpp": []}

    total_tests = len(prompts) * runs * 2
    current = 0

    for prompt_config in prompts:
        prompt = prompt_config["prompt"]
        max_tokens = prompt_config["max_tokens"]
        name = prompt_config["name"]

        print(f"\nBenchmarking prompt: {name}")
        print("-" * 40)

        for run in range(runs):
            current += 1

            # Benchmark Ollama
            if ollama_model:
                print(f"  Ollama run {run + 1}/{runs}...", end=" ", flush=True)
                result = benchmark_ollama(ollama_model, prompt, max_tokens)
                if result:
                    results["ollama"].append(result)
                    print(f"{result.tokens_per_second:.1f} tok/s")
                else:
                    print("failed")

            current += 1

            # Benchmark LlamaCPP
            if llamacpp_model:
                print(f"  LlamaCPP run {run + 1}/{runs}...", end=" ", flush=True)
                result = benchmark_llamacpp(llamacpp_model, prompt, max_tokens)
                if result:
                    results["llamacpp"].append(result)
                    print(f"{result.tokens_per_second:.1f} tok/s")
                else:
                    print("failed")

    return results


def calculate_summary(results: List[BenchmarkResult]) -> Optional[BenchmarkSummary]:
    """Calculate summary statistics from results."""
    if not results:
        return None

    tps_values = [r.tokens_per_second for r in results]
    ttft_values = [r.time_to_first_token for r in results]
    total_times = [r.total_time for r in results]

    return BenchmarkSummary(
        tool=results[0].tool,
        runs=len(results),
        avg_tokens_per_second=statistics.mean(tps_values),
        std_tokens_per_second=statistics.stdev(tps_values) if len(tps_values) > 1 else 0,
        avg_time_to_first_token=statistics.mean(ttft_values),
        avg_total_time=statistics.mean(total_times),
        min_tps=min(tps_values),
        max_tps=max(tps_values)
    )


def print_comparison(
    ollama_summary: Optional[BenchmarkSummary],
    llamacpp_summary: Optional[BenchmarkSummary]
) -> None:
    """Print comparison table."""
    print("\n" + "=" * 60)
    print("SPEED BENCHMARK RESULTS")
    print("=" * 60)

    header = f"{'Metric':<30} {'Ollama':<15} {'LlamaCPP':<15}"
    print(header)
    print("-" * 60)

    def get_val(summary, attr):
        if summary is None:
            return "N/A"
        val = getattr(summary, attr)
        if isinstance(val, float):
            return f"{val:.2f}"
        return str(val)

    metrics = [
        ("Runs", "runs"),
        ("Avg Tokens/sec", "avg_tokens_per_second"),
        ("Std Tokens/sec", "std_tokens_per_second"),
        ("Avg Time to First Token (s)", "avg_time_to_first_token"),
        ("Avg Total Time (s)", "avg_total_time"),
        ("Min Tokens/sec", "min_tps"),
        ("Max Tokens/sec", "max_tps"),
    ]

    for label, attr in metrics:
        ollama_val = get_val(ollama_summary, attr)
        llamacpp_val = get_val(llamacpp_summary, attr)
        print(f"{label:<30} {ollama_val:<15} {llamacpp_val:<15}")

    # Winner comparison
    if ollama_summary and llamacpp_summary:
        print("\n" + "-" * 60)
        if ollama_summary.avg_tokens_per_second > llamacpp_summary.avg_tokens_per_second:
            ratio = ollama_summary.avg_tokens_per_second / llamacpp_summary.avg_tokens_per_second
            print(f"Ollama is {ratio:.2f}x faster on average")
        else:
            ratio = llamacpp_summary.avg_tokens_per_second / ollama_summary.avg_tokens_per_second
            print(f"LlamaCPP is {ratio:.2f}x faster on average")


def save_results(
    results: Dict[str, List[BenchmarkResult]],
    summaries: Dict[str, Optional[BenchmarkSummary]],
    output_path: Path
) -> None:
    """Save results to JSON file."""
    data = {
        "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
        "results": {
            tool: [asdict(r) for r in tool_results]
            for tool, tool_results in results.items()
        },
        "summaries": {
            tool: asdict(summary) if summary else None
            for tool, summary in summaries.items()
        }
    }

    with open(output_path, "w") as f:
        json.dump(data, f, indent=2)

    print(f"\nResults saved to: {output_path}")


def main():
    parser = argparse.ArgumentParser(description="Speed Benchmark: Ollama vs LlamaCPP")
    parser.add_argument(
        "--ollama-model", type=str,
        help="Ollama model name (e.g., llama2:7b)"
    )
    parser.add_argument(
        "--llamacpp-model", type=str,
        help="Path to GGUF model for LlamaCPP"
    )
    parser.add_argument(
        "--runs", type=int, default=3,
        help="Number of runs per prompt (default: 3)"
    )
    parser.add_argument(
        "--output", type=str,
        default="results/speed_benchmark.json",
        help="Output file path"
    )
    parser.add_argument(
        "--n-ctx", type=int, default=2048,
        help="Context size for LlamaCPP"
    )
    parser.add_argument(
        "--n-gpu-layers", type=int, default=0,
        help="GPU layers for LlamaCPP"
    )

    args = parser.parse_args()

    if not args.ollama_model and not args.llamacpp_model:
        print("Error: Specify at least one model to benchmark")
        print("  --ollama-model MODEL_NAME")
        print("  --llamacpp-model /path/to/model.gguf")
        return

    print("=" * 60)
    print("Speed Benchmark: Ollama vs LlamaCPP")
    print("=" * 60)

    # Load LlamaCPP model if specified
    llamacpp_model = None
    if args.llamacpp_model:
        if not LLAMACPP_AVAILABLE:
            print("Error: llama-cpp-python not installed")
        else:
            print(f"Loading LlamaCPP model: {args.llamacpp_model}")
            try:
                llamacpp_model = Llama(
                    model_path=args.llamacpp_model,
                    n_ctx=args.n_ctx,
                    n_gpu_layers=args.n_gpu_layers,
                    verbose=False
                )
                print("LlamaCPP model loaded")
            except Exception as e:
                print(f"Failed to load LlamaCPP model: {e}")

    # Verify Ollama
    if args.ollama_model:
        if not OLLAMA_AVAILABLE:
            print("Error: ollama package not installed")
            args.ollama_model = None
        else:
            print(f"Using Ollama model: {args.ollama_model}")

    # Run benchmarks
    results = run_benchmark_suite(
        ollama_model=args.ollama_model,
        llamacpp_model=llamacpp_model,
        prompts=BENCHMARK_PROMPTS,
        runs=args.runs
    )

    # Calculate summaries
    summaries = {
        "ollama": calculate_summary(results["ollama"]),
        "llamacpp": calculate_summary(results["llamacpp"])
    }

    # Print comparison
    print_comparison(summaries["ollama"], summaries["llamacpp"])

    # Save results
    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    save_results(results, summaries, output_path)


if __name__ == "__main__":
    main()
