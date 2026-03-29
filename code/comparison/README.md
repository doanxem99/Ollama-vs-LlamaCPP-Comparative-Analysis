# Comparative Analysis & Benchmarks

This directory contains benchmarking tools and comparison utilities for evaluating Ollama vs LlamaCPP.

## Directory Structure

```
comparison/
├── benchmarks/
│   ├── speed_benchmark.py    # Tokens/sec, TTFT measurements
│   └── memory_benchmark.py   # Memory usage, load time
├── generate_charts.py        # Visualization generator
├── results/                  # Benchmark output (JSON)
│   └── charts/              # Generated charts (PNG)
└── README.md
```

## Prerequisites

```bash
pip install matplotlib psutil
```

## Running Benchmarks

### Speed Benchmark

Measures inference speed (tokens per second) and latency (time to first token).

```bash
cd code/comparison

# Benchmark both tools
python benchmarks/speed_benchmark.py \
    --ollama-model llama2:7b \
    --llamacpp-model /path/to/llama-2-7b.Q4_K_M.gguf \
    --runs 3

# Benchmark Ollama only
python benchmarks/speed_benchmark.py --ollama-model llama2:7b

# Benchmark LlamaCPP only
python benchmarks/speed_benchmark.py --llamacpp-model /path/to/model.gguf
```

### Memory Benchmark

Measures memory consumption and model load time.

```bash
python benchmarks/memory_benchmark.py \
    --ollama-model llama2:7b \
    --llamacpp-model /path/to/llama-2-7b.Q4_K_M.gguf
```

### Generate Charts

Create visualizations from benchmark results.

```bash
python generate_charts.py \
    --speed-results results/speed_benchmark.json \
    --memory-results results/memory_benchmark.json \
    --output-dir results/charts
```

## Metrics Collected

### Speed Metrics
| Metric | Description |
|--------|-------------|
| Tokens per Second | Generation speed |
| Time to First Token | Initial response latency |
| Total Generation Time | Complete response time |

### Memory Metrics
| Metric | Description |
|--------|-------------|
| Baseline Memory | Memory before model load |
| Post-Load Memory | Memory after model load |
| Peak Memory | Maximum during generation |
| Load Time | Time to load model |

## Output Files

- `results/speed_benchmark.json` - Speed benchmark data
- `results/memory_benchmark.json` - Memory benchmark data
- `results/charts/*.png` - Generated visualizations

## Fair Comparison Guidelines

For accurate comparison:
1. Use the same base model (e.g., llama2 7B)
2. Use equivalent quantization (e.g., Q4_K_M)
3. Run multiple iterations (--runs 3 or more)
4. Close other applications to reduce interference
5. Allow warm-up runs before measuring

## Example Results

After running benchmarks, expect output like:

```
SPEED BENCHMARK RESULTS
============================================================
Metric                         Ollama          LlamaCPP
------------------------------------------------------------
Runs                           12              12
Avg Tokens/sec                 15.23           18.45
Std Tokens/sec                 2.31            1.87
Avg Time to First Token (s)    0.45            0.38
```
