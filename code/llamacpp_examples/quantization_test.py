"""
Model Quantization Comparison with LlamaCPP

This script demonstrates how to compare different quantization levels
using llama-cpp-python. It covers:
1. Loading models with different quantization
2. Comparing generation quality
3. Measuring inference speed differences
4. Memory usage comparison

Requirements:
- llama-cpp-python installed
- Multiple quantized versions of the same model

Usage:
    python quantization_test.py --models model-q4.gguf model-q8.gguf
"""

import argparse
import time
import os
from typing import List, Dict, Tuple
from dataclasses import dataclass
from llama_cpp import Llama


@dataclass
class BenchmarkResult:
    """Stores benchmark results for a model."""
    model_name: str
    file_size_mb: float
    load_time: float
    tokens_per_second: float
    response: str


def get_file_size_mb(path: str) -> float:
    """Get file size in megabytes."""
    return os.path.getsize(path) / (1024 * 1024)


def benchmark_model(
    model_path: str,
    prompt: str,
    max_tokens: int = 100,
    n_ctx: int = 2048
) -> BenchmarkResult:
    """
    Benchmark a single model's performance.

    Args:
        model_path: Path to GGUF model
        prompt: Test prompt
        max_tokens: Tokens to generate
        n_ctx: Context window size

    Returns:
        BenchmarkResult with performance metrics
    """
    model_name = os.path.basename(model_path)
    file_size = get_file_size_mb(model_path)

    print(f"\nBenchmarking: {model_name}")
    print(f"File size: {file_size:.1f} MB")
    print("-" * 40)

    load_start = time.time()
    model = Llama(
        model_path=model_path,
        n_ctx=n_ctx,
        verbose=False
    )
    load_time = time.time() - load_start
    print(f"Load time: {load_time:.2f}s")

    gen_start = time.time()
    output = model(
        prompt,
        max_tokens=max_tokens,
        temperature=0.7,
        echo=False
    )
    gen_time = time.time() - gen_start

    response = output['choices'][0]['text']
    tokens_generated = output['usage']['completion_tokens']
    tokens_per_second = tokens_generated / gen_time

    print(f"Generated {tokens_generated} tokens in {gen_time:.2f}s")
    print(f"Speed: {tokens_per_second:.1f} tokens/sec")

    del model

    return BenchmarkResult(
        model_name=model_name,
        file_size_mb=file_size,
        load_time=load_time,
        tokens_per_second=tokens_per_second,
        response=response.strip()
    )


def compare_quality(results: List[BenchmarkResult]) -> None:
    """Display response quality comparison."""
    print("\n" + "=" * 60)
    print("RESPONSE QUALITY COMPARISON")
    print("=" * 60)

    for result in results:
        print(f"\n{result.model_name}:")
        print("-" * 40)
        print(result.response[:500])
        if len(result.response) > 500:
            print("...")


def compare_performance(results: List[BenchmarkResult]) -> None:
    """Display performance comparison table."""
    print("\n" + "=" * 60)
    print("PERFORMANCE COMPARISON")
    print("=" * 60)

    header = f"{'Model':<30} {'Size (MB)':<12} {'Load (s)':<10} {'Tok/sec':<10}"
    print(header)
    print("-" * 62)

    for result in results:
        row = (
            f"{result.model_name:<30} "
            f"{result.file_size_mb:<12.1f} "
            f"{result.load_time:<10.2f} "
            f"{result.tokens_per_second:<10.1f}"
        )
        print(row)

    if len(results) >= 2:
        print("\n" + "-" * 62)
        base = results[0]
        for i, result in enumerate(results[1:], 1):
            size_ratio = result.file_size_mb / base.file_size_mb
            speed_ratio = result.tokens_per_second / base.tokens_per_second
            print(
                f"{result.model_name} vs {base.model_name}: "
                f"Size {size_ratio:.2f}x, Speed {speed_ratio:.2f}x"
            )


def run_quantization_guide() -> None:
    """Print quantization guide."""
    print("\n" + "=" * 60)
    print("QUANTIZATION GUIDE")
    print("=" * 60)
    print("""
Quantization reduces model size and memory usage by using lower precision:

| Type    | Bits | Size Ratio | Quality | Speed  | Use Case               |
|---------|------|------------|---------|--------|------------------------|
| F16     | 16   | 1.0x       | Best    | Slow   | Reference, accuracy    |
| Q8_0    | 8    | 0.5x       | Great   | Medium | Quality-focused        |
| Q6_K    | 6    | 0.4x       | Good    | Fast   | Balanced               |
| Q5_K_M  | 5    | 0.35x      | Good    | Fast   | Recommended default    |
| Q4_K_M  | 4    | 0.3x       | OK      | Fast   | Memory constrained     |
| Q4_0    | 4    | 0.25x      | Basic   | Fastest| Minimum viable         |
| Q2_K    | 2    | 0.15x      | Poor    | Fastest| Extreme compression    |

K-quants (Q4_K_M, Q5_K_M, etc.) use mixed precision for better quality.

Recommendations:
- Desktop with 16GB+ RAM: Q5_K_M or Q6_K
- Desktop with 8-16GB RAM: Q4_K_M
- Laptop/Mobile: Q4_0 or Q3_K_M
- Quality critical: Q8_0 or F16
""")


def main():
    """Main entry point."""
    parser = argparse.ArgumentParser(
        description='Compare model quantization levels'
    )
    parser.add_argument(
        '--models', type=str, nargs='+',
        help='Paths to GGUF models to compare'
    )
    parser.add_argument(
        '--prompt', type=str,
        default="Explain the concept of machine learning in simple terms:",
        help='Prompt for testing'
    )
    parser.add_argument(
        '--max_tokens', type=int, default=100,
        help='Maximum tokens to generate'
    )
    parser.add_argument(
        '--guide', action='store_true',
        help='Show quantization guide only'
    )

    args = parser.parse_args()

    if args.guide:
        run_quantization_guide()
        return

    if not args.models:
        print("No models specified. Showing quantization guide.")
        run_quantization_guide()
        print("\nUsage: python quantization_test.py --models model1.gguf model2.gguf")
        return

    print("\n" + "=" * 60)
    print("QUANTIZATION COMPARISON TEST")
    print("=" * 60)
    print(f"Prompt: {args.prompt}")
    print(f"Max tokens: {args.max_tokens}")

    results = []
    for model_path in args.models:
        if not os.path.exists(model_path):
            print(f"Warning: Model not found: {model_path}")
            continue

        try:
            result = benchmark_model(
                model_path,
                args.prompt,
                args.max_tokens
            )
            results.append(result)
        except Exception as e:
            print(f"Error benchmarking {model_path}: {e}")

    if results:
        compare_performance(results)
        compare_quality(results)

    run_quantization_guide()


if __name__ == "__main__":
    main()
