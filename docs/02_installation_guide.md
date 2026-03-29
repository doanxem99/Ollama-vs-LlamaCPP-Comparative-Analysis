# Installation Guide

## System Requirements

### Minimum Requirements
Both tools require:
- **Operating System**: Linux, macOS, or Windows
- **RAM**: Minimum 8GB (16GB+ recommended for 7B models)
- **Storage**: 5-50GB depending on model size
- **Internet connection** for initial setup

### Recommended Hardware
For optimal performance:
- **CPU**: Modern multi-core processor with AVX2 support
- **RAM**: 32GB+ for larger models
- **GPU**: NVIDIA GPU with 8GB+ VRAM (optional but recommended)

---

## Ollama Installation

### Linux Installation (Ubuntu/Debian)

Ollama provides an official installation script for Linux systems:

```bash
# Download and run installation script
curl -fsSL https://ollama.com/install.sh | sh

# Verify installation
ollama --version
```

Alternatively, use the provided installation script:

```bash
cd setup
./install_ollama.sh
```

### Starting Ollama Service

```bash
# Start Ollama service
ollama serve
```

This starts the Ollama server on `http://localhost:11434`.

### Pulling Models

In another terminal, pull a model:

```bash
# Pull LLaMA 2 7B model
ollama pull llama2:7b

# List installed models
ollama list
```

### Testing the Installation

```bash
# Run a simple test
ollama run llama2:7b "Hello, how are you?"
```

### Python Library Installation

For programmatic access:

```bash
pip install ollama
```

**Test Python integration:**

```python
import ollama

response = ollama.chat(model='llama2:7b', messages=[
  {
    'role': 'user',
    'content': 'Why is the sky blue?',
  },
])
print(response['message']['content'])
```

---

## LlamaCPP Installation

### Install Build Dependencies

LlamaCPP requires compilation from source. First, install dependencies:

**Ubuntu/Debian:**
```bash
sudo apt-get update
sudo apt-get install build-essential git cmake
```

**macOS:**
```bash
brew install cmake
```

### Clone and Build

```bash
# Clone repository
git clone https://github.com/ggerganov/llama.cpp.git
cd llama.cpp

# Build using make
make -j$(nproc)
```

Alternatively, use the provided installation script:

```bash
cd setup
./install_llamacpp.sh
```

### Building with GPU Support (Optional)

**NVIDIA GPU (CUDA):**
```bash
make clean
make LLAMA_CUBLAS=1 -j$(nproc)
```

**Apple Silicon (Metal):**
```bash
make clean
make LLAMA_METAL=1 -j$(nproc)
```

### Python Bindings Installation

Install `llama-cpp-python` for Python integration:

**CPU-only version:**
```bash
pip install llama-cpp-python
```

**With CUDA support (NVIDIA GPU):**
```bash
CMAKE_ARGS="-DLLAMA_CUBLAS=on" pip install llama-cpp-python
```

**With Metal support (Apple Silicon):**
```bash
CMAKE_ARGS="-DLLAMA_METAL=on" pip install llama-cpp-python
```

### Download Models

LlamaCPP uses GGUF format models. Download from Hugging Face:

```bash
# Create models directory
mkdir -p models

# Example: Download LLaMA 2 7B Q4 quantized model
# Visit https://huggingface.co/TheBloke for pre-quantized models
wget https://huggingface.co/TheBloke/Llama-2-7B-GGUF/resolve/main/llama-2-7b.Q4_K_M.gguf \
  -O models/llama-2-7b-q4.gguf
```

### Testing the Installation

```bash
# Run inference with the main executable
./main -m models/llama-2-7b-q4.gguf \
       -p "Hello, how are you?" \
       -n 50
```

**Test Python bindings:**

```python
from llama_cpp import Llama

llm = Llama(model_path="models/llama-2-7b-q4.gguf")

output = llm("Q: Why is the sky blue? A: ", max_tokens=128)
print(output['choices'][0]['text'])
```

---

## Python Environment Setup

### Create Virtual Environment

```bash
# Create virtual environment
python3 -m venv venv

# Activate virtual environment
source venv/bin/activate  # Linux/Mac
# or
venv\Scripts\activate  # Windows
```

### Install Project Dependencies

```bash
# Install all dependencies from requirements.txt
pip install -r setup/requirements.txt
```

The `requirements.txt` includes:
- `ollama` - Ollama Python library
- `llama-cpp-python` - LlamaCPP Python bindings
- `numpy`, `matplotlib`, `pandas` - For benchmarking and visualization
- `requests`, `fastapi`, `uvicorn` - For API examples
- `tqdm`, `psutil` - Utilities

---

## Troubleshooting Common Issues

### Ollama Issues

**Service not starting:**
- Check if port 11434 is already in use: `lsof -i :11434`
- Verify installation: `ollama --version`
- Check logs: `journalctl -u ollama`

**Model download fails:**
- Check internet connection
- Try downloading again: `ollama pull <model-name>`
- Check available disk space

### LlamaCPP Issues

**Build failures:**
- Ensure all dependencies are installed
- Try cleaning and rebuilding: `make clean && make`
- Check compiler version: `gcc --version` (GCC 7+ recommended)

**Out of memory errors:**
- Use a smaller model
- Use higher quantization level (Q4 instead of Q8)
- Reduce context size: `./main -c 512 ...` (default is 2048)

**Python bindings installation fails:**
- Install with verbose output: `pip install llama-cpp-python --verbose`
- Ensure CMake is installed: `cmake --version`
- Check Python version (3.8+ required)

**Model loading errors:**
- Verify model file format (must be GGUF)
- Check if model file is corrupted (re-download)
- Ensure sufficient RAM for the model size

---

## Verifying Installation

Run this quick verification script:

```bash
# Create verification script
cat > verify_installation.py << 'EOF'
import sys

print("Checking installations...\n")

# Check Ollama
try:
    import ollama
    print("✓ Ollama Python library installed")
except ImportError:
    print("✗ Ollama Python library not found")

# Check LlamaCPP
try:
    import llama_cpp
    print("✓ llama-cpp-python installed")
except ImportError:
    print("✗ llama-cpp-python not found")

# Check other dependencies
try:
    import numpy
    import matplotlib
    import pandas
    print("✓ Data analysis libraries installed")
except ImportError:
    print("✗ Some data analysis libraries missing")

print("\nInstallation check complete!")
EOF

python verify_installation.py
```

---

## Next Steps

After successful installation:

1. **Test basic functionality** with simple prompts
2. **Explore model options** - try different models and quantization levels
3. **Run example code** from the `code/` directory
4. **Start developing** your own applications

Refer to the respective analysis chapters (4 and 5) for detailed usage examples.
