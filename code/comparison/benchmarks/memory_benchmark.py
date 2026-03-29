"""
Memory Benchmark: Ollama vs LlamaCPP

This script measures and compares memory usage between Ollama and LlamaCPP.
Metrics collected:
1. Model load memory footprint
2. Peak memory during generation
3. Memory per context token
4. Load time comparison

Requirements:
- Ollama installed and running with a model
- llama-cpp-python installed with a GGUF model
- psutil for memory monitoring

Usage:
    python memory_benchmark.py --ollama-model llama2:7b --llamacpp-model /path/to/model.gguf
"""

import argparse
import json
import os
import time
from dataclasses import dataclass, asdict
from typing import Optional, Dict, List
from pathlib import Path

try:
    import psutil
    PSUTIL_AVAILABLE = True
except ImportError:
    PSUTIL_AVAILABLE = False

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
class MemorySnapshot:
    """Memory usage snapshot."""
    rss_mb: float  # Resident Set Size
    vms_mb: float  # Virtual Memory Size
    timestamp: float


@dataclass
class MemoryBenchmarkResult:
    """Memory benchmark result for a tool."""
    tool: str
    model_file_size_mb: float
    load_time_seconds: float
    baseline_memory_mb: float
    post_load_memory_mb: float
    peak_memory_mb: float
    memory_increase_mb: float
    context_size: int


def get_process_memory() -> MemorySnapshot:
    """Get current process memory usage."""
    if not PSUTIL_AVAILABLE:
        return MemorySnapshot(0, 0, time.time())

    process = psutil.Process(os.getpid())
    mem_info = process.memory_info()

    return MemorySnapshot(
        rss_mb=mem_info.rss / (1024 * 1024),
        vms_mb=mem_info.vms / (1024 * 1024),
        timestamp=time.time()
    )


def get_file_size_mb(path: str) -> float:
    """Get file size in MB."""
    try:
        return os.path.getsize(path) / (1024 * 1024)
    except OSError:
        return 0


def benchmark_llamacpp_memory(
    model_path: str,
    n_ctx: int = 2048,
    n_gpu_layers: int = 0
) -> Optional[MemoryBenchmarkResult]:
    """
    Benchmark LlamaCPP memory usage.

    Args:
        model_path: Path to GGUF model
        n_ctx: Context window size
        n_gpu_layers: GPU layers to offload

    Returns:
        MemoryBenchmarkResult or None
    """
    if not LLAMACPP_AVAILABLE:
        print("LlamaCPP not available")
        return None

    print("\nBenchmarking LlamaCPP memory usage...")
    print("-" * 40)

    # Get baseline memory
    baseline = get_process_memory()
    print(f"Baseline memory: {baseline.rss_mb:.1f} MB")

    # Load model and measure
    print(f"Loading model: {model_path}")
    load_start = time.perf_counter()

    try:
        model = Llama(
            model_path=model_path,
            n_ctx=n_ctx,
            n_gpu_layers=n_gpu_layers,
            verbose=False
        )
    except Exception as e:
        print(f"Failed to load model: {e}")
        return None

    load_time = time.perf_counter() - load_start
    post_load = get_process_memory()
    print(f"Post-load memory: {post_load.rss_mb:.1f} MB")
    print(f"Load time: {load_time:.2f}s")

    # Generate some tokens to measure peak memory
    print("Generating tokens to measure peak memory...")
    peak_memory = post_load.rss_mb

    try:
        output = model(
            "Write a detailed explanation of machine learning.",
            max_tokens=200,
            echo=False
        )

        current = get_process_memory()
        peak_memory = max(peak_memory, current.rss_mb)

    except Exception as e:
        print(f"Generation error: {e}")

    print(f"Peak memory: {peak_memory:.1f} MB")

    # Cleanup
    del model

    return MemoryBenchmarkResult(
        tool="llamacpp",
        model_file_size_mb=get_file_size_mb(model_path),
        load_time_seconds=load_time,
        baseline_memory_mb=baseline.rss_mb,
        post_load_memory_mb=post_load.rss_mb,
        peak_memory_mb=peak_memory,
        memory_increase_mb=peak_memory - baseline.rss_mb,
        context_size=n_ctx
    )


def benchmark_ollama_memory(
    model_name: str
) -> Optional[MemoryBenchmarkResult]:
    """
    Benchmark Ollama memory usage.

    Note: Ollama runs as a separate service, so we measure
    the service process memory, not the Python process.

    Args:
        model_name: Ollama model name

    Returns:
        MemoryBenchmarkResult or None
    """
    if not OLLAMA_AVAILABLE:
        print("Ollama not available")
        return None

    if not PSUTIL_AVAILABLE:
        print("psutil required for memory monitoring")
        return None

    print("\nBenchmarking Ollama memory usage...")
    print("-" * 40)

    # Find Ollama process
    ollama_process = None
    for proc in psutil.process_iter(['name', 'pid']):
        try:
            if 'ollama' in proc.info['name'].lower():
                ollama_process = proc
                break
        except (psutil.NoSuchProcess, psutil.AccessDenied):
            continue

    if not ollama_process:
        print("Ollama process not found. Is it running?")
        # Fall back to measuring Python process only
        baseline = get_process_memory()
    else:
        print(f"Found Ollama process: PID {ollama_process.pid}")
        baseline_mem = ollama_process.memory_info()
        baseline = MemorySnapshot(
            rss_mb=baseline_mem.rss / (1024 * 1024),
            vms_mb=baseline_mem.vms / (1024 * 1024),
            timestamp=time.time()
        )

    print(f"Baseline memory: {baseline.rss_mb:.1f} MB")

    # Load model by making a request
    print(f"Loading model: {model_name}")
    load_start = time.perf_counter()

    try:
        # First request loads the model
        response = ollama.generate(
            model=model_name,
            prompt="Hello",
            options={"num_predict": 1}
        )
    except Exception as e:
        print(f"Failed to load model: {e}")
        return None

    load_time = time.perf_counter() - load_start

    # Measure post-load memory
    if ollama_process:
        try:
            post_load_mem = ollama_process.memory_info()
            post_load = MemorySnapshot(
                rss_mb=post_load_mem.rss / (1024 * 1024),
                vms_mb=post_load_mem.vms / (1024 * 1024),
                timestamp=time.time()
            )
        except psutil.NoSuchProcess:
            post_load = get_process_memory()
    else:
        post_load = get_process_memory()

    print(f"Post-load memory: {post_load.rss_mb:.1f} MB")
    print(f"Load time: {load_time:.2f}s")

    # Generate tokens to measure peak
    print("Generating tokens to measure peak memory...")
    peak_memory = post_load.rss_mb

    try:
        response = ollama.generate(
            model=model_name,
            prompt="Write a detailed explanation of machine learning.",
            options={"num_predict": 200}
        )

        if ollama_process:
            try:
                current_mem = ollama_process.memory_info()
                peak_memory = max(peak_memory, current_mem.rss / (1024 * 1024))
            except psutil.NoSuchProcess:
                pass

    except Exception as e:
        print(f"Generation error: {e}")

    print(f"Peak memory: {peak_memory:.1f} MB")

    return MemoryBenchmarkResult(
        tool="ollama",
        model_file_size_mb=0,  # Ollama manages model storage internally
        load_time_seconds=load_time,
        baseline_memory_mb=baseline.rss_mb,
        post_load_memory_mb=post_load.rss_mb,
        peak_memory_mb=peak_memory,
        memory_increase_mb=peak_memory - baseline.rss_mb,
        context_size=2048  # Default Ollama context
    )


def print_comparison(
    ollama_result: Optional[MemoryBenchmarkResult],
    llamacpp_result: Optional[MemoryBenchmarkResult]
) -> None:
    """Print memory comparison table."""
    print("\n" + "=" * 60)
    print("MEMORY BENCHMARK RESULTS")
    print("=" * 60)

    header = f"{'Metric':<30} {'Ollama':<15} {'LlamaCPP':<15}"
    print(header)
    print("-" * 60)

    def get_val(result, attr):
        if result is None:
            return "N/A"
        val = getattr(result, attr)
        if isinstance(val, float):
            return f"{val:.1f}"
        return str(val)

    metrics = [
        ("Model File Size (MB)", "model_file_size_mb"),
        ("Load Time (s)", "load_time_seconds"),
        ("Baseline Memory (MB)", "baseline_memory_mb"),
        ("Post-Load Memory (MB)", "post_load_memory_mb"),
        ("Peak Memory (MB)", "peak_memory_mb"),
        ("Memory Increase (MB)", "memory_increase_mb"),
        ("Context Size", "context_size"),
    ]

    for label, attr in metrics:
        ollama_val = get_val(ollama_result, attr)
        llamacpp_val = get_val(llamacpp_result, attr)
        print(f"{label:<30} {ollama_val:<15} {llamacpp_val:<15}")

    # Analysis
    if ollama_result and llamacpp_result:
        print("\n" + "-" * 60)
        print("Analysis:")

        load_diff = ollama_result.load_time_seconds - llamacpp_result.load_time_seconds
        if load_diff > 0:
            print(f"  LlamaCPP loads {abs(load_diff):.2f}s faster")
        else:
            print(f"  Ollama loads {abs(load_diff):.2f}s faster")

        mem_diff = ollama_result.peak_memory_mb - llamacpp_result.peak_memory_mb
        if mem_diff > 0:
            print(f"  LlamaCPP uses {abs(mem_diff):.1f} MB less memory")
        else:
            print(f"  Ollama uses {abs(mem_diff):.1f} MB less memory")


def save_results(
    results: Dict[str, Optional[MemoryBenchmarkResult]],
    output_path: Path
) -> None:
    """Save results to JSON."""
    data = {
        "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
        "results": {
            tool: asdict(result) if result else None
            for tool, result in results.items()
        }
    }

    with open(output_path, "w") as f:
        json.dump(data, f, indent=2)

    print(f"\nResults saved to: {output_path}")


def main():
    parser = argparse.ArgumentParser(description="Memory Benchmark: Ollama vs LlamaCPP")
    parser.add_argument(
        "--ollama-model", type=str,
        help="Ollama model name"
    )
    parser.add_argument(
        "--llamacpp-model", type=str,
        help="Path to GGUF model"
    )
    parser.add_argument(
        "--output", type=str,
        default="results/memory_benchmark.json",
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

    if not PSUTIL_AVAILABLE:
        print("Warning: psutil not installed. Install with: pip install psutil")
        print("Memory measurements may be limited.")

    if not args.ollama_model and not args.llamacpp_model:
        print("Error: Specify at least one model to benchmark")
        return

    print("=" * 60)
    print("Memory Benchmark: Ollama vs LlamaCPP")
    print("=" * 60)

    results = {}

    # Benchmark LlamaCPP
    if args.llamacpp_model:
        results["llamacpp"] = benchmark_llamacpp_memory(
            model_path=args.llamacpp_model,
            n_ctx=args.n_ctx,
            n_gpu_layers=args.n_gpu_layers
        )
    else:
        results["llamacpp"] = None

    # Benchmark Ollama
    if args.ollama_model:
        results["ollama"] = benchmark_ollama_memory(args.ollama_model)
    else:
        results["ollama"] = None

    # Print comparison
    print_comparison(results.get("ollama"), results.get("llamacpp"))

    # Save results
    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    save_results(results, output_path)


if __name__ == "__main__":
    main()
