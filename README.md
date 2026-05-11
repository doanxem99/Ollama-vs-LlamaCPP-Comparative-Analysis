# Ollama vs LlamaCPP: Comparative Analysis

A comprehensive comparative study of two popular Large Language Model (LLM) inference tools: **Ollama** and **LlamaCPP**.

## Team
- Truong Quang Huy - 23127530
- Nguyen Dinh Manh - 23127088
- Nguyen Bach Khoa - 23127066

### Instructors
- Le Ngoc Thanh
- Nguyen Ngoc Thao
- Nguyen Thanh Tinh
- Huynh Lam Hai Dang

## Project Overview

This project provides an in-depth analysis comparing Ollama and LlamaCPP, covering:
- Architecture and design philosophy
- Installation and setup procedures
- Performance benchmarking
- Ease of use and developer experience
- Code examples and demonstrations
- Use case recommendations

**Course:** Introduction to Big Data
**Institution:** University of Science - VNUHCM

## Objectives

1. Understand the architecture and design of both tools
2. Compare performance through scientific benchmarking
3. Analyze ease of use and developer experience
4. Identify appropriate use cases for each tool
5. Provide evidence-based recommendations

## Quick Start

### Prerequisites

- OS: Linux, macOS, or Windows with WSL
- RAM: 8GB minimum (16GB+ recommended)
- Storage: 10GB+ free space
- Python: 3.8 or higher

### Installation

1. Clone the repository:
   ```bash
   git clone <repository-url>
   cd project
   ```

2. Set up Python environment:
   ```bash
   python3 -m venv venv
   source venv/bin/activate  # Linux/Mac
   pip install -r requirements.txt
   ```

3. Install Ollama:
   ```bash
   cd setup
   ./install_ollama.sh
   ```

4. Install LlamaCPP:
   ```bash
   ./install_llamacpp.sh
   ```

5. Pull a test model:
   ```bash
   ollama pull llama2:7b
   ```

6. Download a GGUF model:
   ```bash
   mkdir -p models
   # See models/README.md for where to download GGUFs and which quantization to pick
   ```

See [Installation Guide](docs/02_installation_guide.md) for detailed instructions.

## Documentation

### Markdown Documentation (docs/)
- [01 - Introduction](docs/01_introduction.md)
- [02 - Installation Guide](docs/02_installation_guide.md)
- [03 - Theoretical Background](docs/03_theoretical_background.md)

### LaTeX Report (tex/)
Compile the full report:
```bash
cd tex
pdflatex main.tex
pdflatex main.tex  # Run twice for TOC
```

## Code Examples

### Ollama Examples
```bash
cd code/ollama_examples
python basic_chat.py              # Simple text generation
python streaming_example.py       # Streaming responses
python advanced_chatbot.py        # Chatbot with history
```

### LlamaCPP Examples
```bash
cd code/llamacpp_examples
python basic_inference.py         # Simple inference
python advanced_chat.py           # Interactive chat
```

## GUI Usage (Web/Desktop)

Both tools can be used from the terminal/API, but they also have a convenient GUI for interactive chatting.

### Ollama GUI

1. Make sure Ollama is running (desktop app or `ollama serve`).
2. Pull a model once (e.g., `ollama pull gemma3` or `ollama pull llama2:7b`).
3. In the GUI, select the model and start chatting.

![Ollama GUI](docs/images/ollama.png)

### llama.cpp Web UI

1. Build llama.cpp via `setup/install_llamacpp.sh` (or build it manually).
2. Download a GGUF model into `models/` (see `models/README.md`).
3. Start the local web server:

```bash
# If you ran the install script from ./setup, binaries live here:
./setup/llama.cpp/build/bin/llama-server -m models/llama-2-7b.Q4_K_M.gguf --port 8080

# Some llama.cpp versions output `server` instead of `llama-server`.
./setup/llama.cpp/build/bin/server -m models/llama-2-7b.Q4_K_M.gguf --port 8080
```

Then open: http://127.0.0.1:8080

![llama.cpp Web UI](docs/images/llama.png)

### Benchmarks (Recommended: Kaggle)

The main benchmark in this project is designed to be run on Kaggle for a consistent GPU environment.
Use the notebook: [kaggle_full-benchmark-ollama-llamacpp.ipynb](kaggle_full-benchmark-ollama-llamacpp.ipynb)

**Kaggle settings**
- Settings → Accelerator → GPU (T4 x2)
- Settings → Internet → On

**Run**
1. Upload/open the notebook in Kaggle
2. Run all cells
3. Download artifacts from the Output tab:
   - `llamacpp_results.json`
   - `ollama_results.json`
   - `comparison_summary.csv`
   - `comparison_chart.png`
   - `latex_table.tex`

The latest exported artifacts in this repo are under `output/comparison/`.

### Benchmarks (Local scripts)

```bash
cd code/comparison
python benchmarks/speed_benchmark.py --ollama-model llama2:7b --llamacpp-model ../../models/llama-2-7b.Q4_K_M.gguf
python benchmarks/memory_benchmark.py --ollama-model llama2:7b --llamacpp-model ../../models/llama-2-7b.Q4_K_M.gguf
python generate_charts.py
```

See [tmp/HOMEWORK_PLAN.md](tmp/HOMEWORK_PLAN.md) for detailed breakdown.

## Research Methodology

1. Literature Review: Study official docs, papers, and community resources
2. Hands-on Implementation: Practical experience with both tools
3. Code Development: Basic and advanced examples
4. Benchmarking: Scientific performance measurement
5. Comparative Analysis: Systematic feature and performance comparison

## Key Comparison Areas

| Aspect | Description |
|--------|-------------|
| Architecture | Design philosophy and implementation |
| Installation | Setup complexity and requirements |
| API Design | Developer experience and ease of use |
| Performance | Speed, memory, and resource efficiency |
| Model Management | How models are handled |
| Customization | Flexibility and configuration options |
| Use Cases | Optimal scenarios for each tool |

## Technologies Used

- Programming: Python 3.8+, Bash
- LLM Tools: Ollama, LlamaCPP (llama.cpp)
- Analysis: NumPy, Pandas, Matplotlib
- Documentation: LaTeX, Markdown
- Version Control: Git

## Troubleshooting

### Common Issues

**Ollama service won't start:**
```bash
# Check if port is in use
lsof -i :11434
# Verify installation
ollama --version
```

**LlamaCPP build fails:**
```bash
# Clean and rebuild
cd llama.cpp
make clean
make -j$(nproc)
```

**Out of memory errors:**
- Use smaller models (7B instead of 13B)
- Use higher quantization (Q4 instead of Q8)
- Reduce context size

See [Installation Guide](docs/02_installation_guide.md) for more troubleshooting tips.

## Acknowledgments

- Ollama development team
- Georgi Gerganov and llama.cpp contributors
- Meta AI for LLaMA models
- The open-source LLM community
