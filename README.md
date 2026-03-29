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
   pip install -r setup/requirements.txt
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
   # Visit https://huggingface.co/TheBloke for models
   ```

See [Installation Guide](docs/02_installation_guide.md) for detailed instructions.

## Documentation

### Markdown Documentation (docs/)
- [01 - Introduction](docs/01_introduction.md)
- [02 - Installation Guide](docs/02_installation_guide.md)
- [03 - Theoretical Background](docs/03_theoretical_background.md)
- More chapters coming in Weeks 2-5

### LaTeX Report (tex/)
Compile the full report:
```bash
cd tex
pdflatex main.tex
pdflatex main.tex  # Run twice for TOC
```

## Code Examples

### Ollama Examples (Week 2)
```bash
cd code/ollama_examples
python basic_chat.py              # Simple text generation
python streaming_example.py       # Streaming responses
python advanced_chatbot.py        # Chatbot with history
```

### LlamaCPP Examples (Week 3)
```bash
cd code/llamacpp_examples
python basic_inference.py         # Simple inference
python advanced_chat.py           # Interactive chat
```

### Benchmarks (Week 4)
```bash
cd code/comparison
python benchmarks/speed_benchmark.py
python benchmarks/memory_benchmark.py
python generate_charts.py
```

See [HOMEWORK_PLAN.md](HOMEWORK_PLAN.md) for detailed breakdown.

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

---

**Last Updated:** Week 2 - March 2026
