"""
Generate Benchmark Charts

This script creates visualizations from benchmark results for the report.
Charts generated:
1. Speed comparison bar chart
2. Memory usage comparison
3. Time to first token comparison
4. Combined performance overview

Requirements:
- matplotlib
- pandas (optional)
- JSON benchmark results

Usage:
    python generate_charts.py --speed-results results/speed_benchmark.json
    python generate_charts.py --speed-results results/speed_benchmark.json --memory-results results/memory_benchmark.json
"""

import argparse
import json
from pathlib import Path
from typing import Dict, Any, Optional

try:
    import matplotlib.pyplot as plt
    import matplotlib.patches as mpatches
    MATPLOTLIB_AVAILABLE = True
except ImportError:
    MATPLOTLIB_AVAILABLE = False


# Color scheme for consistent visualization
COLORS = {
    "ollama": "#4CAF50",      # Green
    "llamacpp": "#2196F3",    # Blue
    "background": "#f5f5f5",
    "grid": "#e0e0e0"
}


def load_json(path: str) -> Optional[Dict[str, Any]]:
    """Load JSON file."""
    try:
        with open(path, 'r') as f:
            return json.load(f)
    except (FileNotFoundError, json.JSONDecodeError) as e:
        print(f"Error loading {path}: {e}")
        return None


def create_speed_chart(data: Dict[str, Any], output_dir: Path) -> None:
    """
    Create speed comparison bar chart.

    Args:
        data: Speed benchmark results
        output_dir: Directory to save chart
    """
    summaries = data.get("summaries", {})
    ollama = summaries.get("ollama")
    llamacpp = summaries.get("llamacpp")

    if not ollama and not llamacpp:
        print("No speed data available")
        return

    fig, ax = plt.subplots(figsize=(10, 6))

    tools = []
    tps_values = []
    tps_errors = []

    if ollama:
        tools.append("Ollama")
        tps_values.append(ollama["avg_tokens_per_second"])
        tps_errors.append(ollama["std_tokens_per_second"])

    if llamacpp:
        tools.append("LlamaCPP")
        tps_values.append(llamacpp["avg_tokens_per_second"])
        tps_errors.append(llamacpp["std_tokens_per_second"])

    colors = [COLORS["ollama"] if t == "Ollama" else COLORS["llamacpp"] for t in tools]

    bars = ax.bar(tools, tps_values, yerr=tps_errors, capsize=5, color=colors, edgecolor='black')

    ax.set_ylabel("Tokens per Second", fontsize=12)
    ax.set_title("Inference Speed Comparison", fontsize=14, fontweight='bold')
    ax.set_facecolor(COLORS["background"])
    ax.grid(axis='y', linestyle='--', alpha=0.7, color=COLORS["grid"])

    # Add value labels on bars
    for bar, val in zip(bars, tps_values):
        ax.annotate(f'{val:.1f}',
                    xy=(bar.get_x() + bar.get_width() / 2, bar.get_height()),
                    xytext=(0, 3),
                    textcoords="offset points",
                    ha='center', va='bottom', fontsize=11, fontweight='bold')

    plt.tight_layout()
    output_path = output_dir / "speed_comparison.png"
    plt.savefig(output_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"Saved: {output_path}")


def create_ttft_chart(data: Dict[str, Any], output_dir: Path) -> None:
    """
    Create time-to-first-token comparison chart.

    Args:
        data: Speed benchmark results
        output_dir: Directory to save chart
    """
    summaries = data.get("summaries", {})
    ollama = summaries.get("ollama")
    llamacpp = summaries.get("llamacpp")

    if not ollama and not llamacpp:
        return

    fig, ax = plt.subplots(figsize=(10, 6))

    tools = []
    ttft_values = []

    if ollama:
        tools.append("Ollama")
        ttft_values.append(ollama["avg_time_to_first_token"])

    if llamacpp:
        tools.append("LlamaCPP")
        ttft_values.append(llamacpp["avg_time_to_first_token"])

    colors = [COLORS["ollama"] if t == "Ollama" else COLORS["llamacpp"] for t in tools]

    bars = ax.bar(tools, ttft_values, color=colors, edgecolor='black')

    ax.set_ylabel("Time to First Token (seconds)", fontsize=12)
    ax.set_title("Latency Comparison (Lower is Better)", fontsize=14, fontweight='bold')
    ax.set_facecolor(COLORS["background"])
    ax.grid(axis='y', linestyle='--', alpha=0.7, color=COLORS["grid"])

    for bar, val in zip(bars, ttft_values):
        ax.annotate(f'{val:.3f}s',
                    xy=(bar.get_x() + bar.get_width() / 2, bar.get_height()),
                    xytext=(0, 3),
                    textcoords="offset points",
                    ha='center', va='bottom', fontsize=11, fontweight='bold')

    plt.tight_layout()
    output_path = output_dir / "ttft_comparison.png"
    plt.savefig(output_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"Saved: {output_path}")


def create_memory_chart(data: Dict[str, Any], output_dir: Path) -> None:
    """
    Create memory usage comparison chart.

    Args:
        data: Memory benchmark results
        output_dir: Directory to save chart
    """
    results = data.get("results", {})
    ollama = results.get("ollama")
    llamacpp = results.get("llamacpp")

    if not ollama and not llamacpp:
        print("No memory data available")
        return

    fig, ax = plt.subplots(figsize=(10, 6))

    tools = []
    baseline = []
    peak = []

    if ollama:
        tools.append("Ollama")
        baseline.append(ollama["baseline_memory_mb"])
        peak.append(ollama["peak_memory_mb"])

    if llamacpp:
        tools.append("LlamaCPP")
        baseline.append(llamacpp["baseline_memory_mb"])
        peak.append(llamacpp["peak_memory_mb"])

    x = range(len(tools))
    width = 0.35

    bars1 = ax.bar([i - width/2 for i in x], baseline, width,
                   label='Baseline', color='#90CAF9', edgecolor='black')
    bars2 = ax.bar([i + width/2 for i in x], peak, width,
                   label='Peak', color='#1976D2', edgecolor='black')

    ax.set_ylabel("Memory Usage (MB)", fontsize=12)
    ax.set_title("Memory Usage Comparison", fontsize=14, fontweight='bold')
    ax.set_xticks(x)
    ax.set_xticklabels(tools)
    ax.legend()
    ax.set_facecolor(COLORS["background"])
    ax.grid(axis='y', linestyle='--', alpha=0.7, color=COLORS["grid"])

    # Add value labels
    for bars in [bars1, bars2]:
        for bar in bars:
            height = bar.get_height()
            ax.annotate(f'{height:.0f}',
                        xy=(bar.get_x() + bar.get_width() / 2, height),
                        xytext=(0, 3),
                        textcoords="offset points",
                        ha='center', va='bottom', fontsize=10)

    plt.tight_layout()
    output_path = output_dir / "memory_comparison.png"
    plt.savefig(output_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"Saved: {output_path}")


def create_load_time_chart(data: Dict[str, Any], output_dir: Path) -> None:
    """
    Create load time comparison chart.

    Args:
        data: Memory benchmark results (contains load time)
        output_dir: Directory to save chart
    """
    results = data.get("results", {})
    ollama = results.get("ollama")
    llamacpp = results.get("llamacpp")

    if not ollama and not llamacpp:
        return

    fig, ax = plt.subplots(figsize=(10, 6))

    tools = []
    load_times = []

    if ollama:
        tools.append("Ollama")
        load_times.append(ollama["load_time_seconds"])

    if llamacpp:
        tools.append("LlamaCPP")
        load_times.append(llamacpp["load_time_seconds"])

    colors = [COLORS["ollama"] if t == "Ollama" else COLORS["llamacpp"] for t in tools]

    bars = ax.bar(tools, load_times, color=colors, edgecolor='black')

    ax.set_ylabel("Load Time (seconds)", fontsize=12)
    ax.set_title("Model Load Time Comparison", fontsize=14, fontweight='bold')
    ax.set_facecolor(COLORS["background"])
    ax.grid(axis='y', linestyle='--', alpha=0.7, color=COLORS["grid"])

    for bar, val in zip(bars, load_times):
        ax.annotate(f'{val:.2f}s',
                    xy=(bar.get_x() + bar.get_width() / 2, bar.get_height()),
                    xytext=(0, 3),
                    textcoords="offset points",
                    ha='center', va='bottom', fontsize=11, fontweight='bold')

    plt.tight_layout()
    output_path = output_dir / "load_time_comparison.png"
    plt.savefig(output_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"Saved: {output_path}")


def create_combined_overview(
    speed_data: Optional[Dict],
    memory_data: Optional[Dict],
    output_dir: Path
) -> None:
    """
    Create combined 2x2 overview chart.

    Args:
        speed_data: Speed benchmark results
        memory_data: Memory benchmark results
        output_dir: Directory to save chart
    """
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    fig.suptitle("Ollama vs LlamaCPP: Performance Overview", fontsize=16, fontweight='bold')

    # Speed comparison (top-left)
    ax1 = axes[0, 0]
    if speed_data:
        summaries = speed_data.get("summaries", {})
        tools = []
        values = []
        if summaries.get("ollama"):
            tools.append("Ollama")
            values.append(summaries["ollama"]["avg_tokens_per_second"])
        if summaries.get("llamacpp"):
            tools.append("LlamaCPP")
            values.append(summaries["llamacpp"]["avg_tokens_per_second"])

        if tools:
            colors = [COLORS["ollama"] if t == "Ollama" else COLORS["llamacpp"] for t in tools]
            ax1.bar(tools, values, color=colors, edgecolor='black')
            ax1.set_title("Tokens per Second", fontweight='bold')
            ax1.set_ylabel("Tokens/sec")

    # TTFT comparison (top-right)
    ax2 = axes[0, 1]
    if speed_data:
        summaries = speed_data.get("summaries", {})
        tools = []
        values = []
        if summaries.get("ollama"):
            tools.append("Ollama")
            values.append(summaries["ollama"]["avg_time_to_first_token"])
        if summaries.get("llamacpp"):
            tools.append("LlamaCPP")
            values.append(summaries["llamacpp"]["avg_time_to_first_token"])

        if tools:
            colors = [COLORS["ollama"] if t == "Ollama" else COLORS["llamacpp"] for t in tools]
            ax2.bar(tools, values, color=colors, edgecolor='black')
            ax2.set_title("Time to First Token", fontweight='bold')
            ax2.set_ylabel("Seconds")

    # Memory comparison (bottom-left)
    ax3 = axes[1, 0]
    if memory_data:
        results = memory_data.get("results", {})
        tools = []
        values = []
        if results.get("ollama"):
            tools.append("Ollama")
            values.append(results["ollama"]["peak_memory_mb"])
        if results.get("llamacpp"):
            tools.append("LlamaCPP")
            values.append(results["llamacpp"]["peak_memory_mb"])

        if tools:
            colors = [COLORS["ollama"] if t == "Ollama" else COLORS["llamacpp"] for t in tools]
            ax3.bar(tools, values, color=colors, edgecolor='black')
            ax3.set_title("Peak Memory Usage", fontweight='bold')
            ax3.set_ylabel("MB")

    # Load time comparison (bottom-right)
    ax4 = axes[1, 1]
    if memory_data:
        results = memory_data.get("results", {})
        tools = []
        values = []
        if results.get("ollama"):
            tools.append("Ollama")
            values.append(results["ollama"]["load_time_seconds"])
        if results.get("llamacpp"):
            tools.append("LlamaCPP")
            values.append(results["llamacpp"]["load_time_seconds"])

        if tools:
            colors = [COLORS["ollama"] if t == "Ollama" else COLORS["llamacpp"] for t in tools]
            ax4.bar(tools, values, color=colors, edgecolor='black')
            ax4.set_title("Model Load Time", fontweight='bold')
            ax4.set_ylabel("Seconds")

    # Style all axes
    for ax in axes.flat:
        ax.set_facecolor(COLORS["background"])
        ax.grid(axis='y', linestyle='--', alpha=0.7, color=COLORS["grid"])

    # Add legend
    ollama_patch = mpatches.Patch(color=COLORS["ollama"], label='Ollama')
    llamacpp_patch = mpatches.Patch(color=COLORS["llamacpp"], label='LlamaCPP')
    fig.legend(handles=[ollama_patch, llamacpp_patch], loc='lower center', ncol=2, fontsize=12)

    plt.tight_layout(rect=[0, 0.03, 1, 0.95])
    output_path = output_dir / "performance_overview.png"
    plt.savefig(output_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"Saved: {output_path}")


def main():
    parser = argparse.ArgumentParser(description="Generate benchmark charts")
    parser.add_argument(
        "--speed-results", type=str,
        help="Path to speed benchmark JSON"
    )
    parser.add_argument(
        "--memory-results", type=str,
        help="Path to memory benchmark JSON"
    )
    parser.add_argument(
        "--output-dir", type=str,
        default="results/charts",
        help="Output directory for charts"
    )

    args = parser.parse_args()

    if not MATPLOTLIB_AVAILABLE:
        print("Error: matplotlib not installed")
        print("Install with: pip install matplotlib")
        return

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    print("=" * 60)
    print("Generating Benchmark Charts")
    print("=" * 60)

    speed_data = None
    memory_data = None

    if args.speed_results:
        speed_data = load_json(args.speed_results)
        if speed_data:
            create_speed_chart(speed_data, output_dir)
            create_ttft_chart(speed_data, output_dir)

    if args.memory_results:
        memory_data = load_json(args.memory_results)
        if memory_data:
            create_memory_chart(memory_data, output_dir)
            create_load_time_chart(memory_data, output_dir)

    if speed_data or memory_data:
        create_combined_overview(speed_data, memory_data, output_dir)

    print("\nDone!")


if __name__ == "__main__":
    main()
