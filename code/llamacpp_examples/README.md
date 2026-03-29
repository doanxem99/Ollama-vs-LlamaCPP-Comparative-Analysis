# LlamaCPP Examples

This directory contains Python and shell examples demonstrating llama.cpp capabilities for local LLM inference.

## Prerequisites

- llama.cpp built from source (see `setup/install_llamacpp.sh`)
- llama-cpp-python installed: `pip install llama-cpp-python`
- A GGUF model file downloaded locally

### Installing llama-cpp-python

For CPU-only:
```bash
pip install llama-cpp-python
```

For CUDA GPU support:
```bash
CMAKE_ARGS="-DGGML_CUDA=on" pip install llama-cpp-python
```

For Apple Metal:
```bash
CMAKE_ARGS="-DGGML_METAL=on" pip install llama-cpp-python
```

## Files

### basic_inference.py

Demonstrates fundamental llama-cpp-python usage including model loading, text completion, chat completion, temperature comparison, and stop token handling.

```bash
cd code/llamacpp_examples
python basic_inference.py --model /path/to/model.gguf
python basic_inference.py --model /path/to/model.gguf --n_gpu_layers 35
```

### cli_usage.sh

Shell script demonstrating llama.cpp command-line operations including text generation, interactive mode, server mode, and quantization commands.

```bash
chmod +x cli_usage.sh
./cli_usage.sh /path/to/model.gguf
```

### advanced_chat.py

Full-featured interactive chatbot with conversation history, streaming responses, and runtime parameter adjustment.

```bash
# Interactive mode
python advanced_chat.py --model /path/to/model.gguf

# Demo mode
python advanced_chat.py --model /path/to/model.gguf --demo

# With GPU acceleration
python advanced_chat.py --model /path/to/model.gguf --n_gpu_layers 35
```

Commands in interactive mode:
- `/help` - Show available commands
- `/stats` - Display conversation statistics
- `/temp 0.8` - Adjust temperature
- `/clear` - Reset conversation
- `/quit` - Exit

### quantization_test.py

Compare different quantization levels for quality and performance.

```bash
# Show quantization guide
python quantization_test.py --guide

# Compare models
python quantization_test.py --models model-q4.gguf model-q8.gguf
```

## Key Parameters

| Parameter | Description | Typical Values |
|-----------|-------------|----------------|
| n_ctx | Context window size | 2048-8192 |
| n_gpu_layers | GPU offload layers | 0 (CPU) to 35+ |
| temperature | Randomness | 0.1-1.0 |
| top_p | Nucleus sampling | 0.9 |
| top_k | Top-k sampling | 40 |
| repeat_penalty | Repetition control | 1.1 |

## Model Sources

Download GGUF models from:
- Hugging Face: https://huggingface.co/models?sort=downloads&search=gguf
- TheBloke's quantizations: https://huggingface.co/TheBloke

## Troubleshooting

**Model loading fails**
- Ensure the file is in GGUF format (not GGML)
- Check file integrity (re-download if corrupted)

**Out of memory**
- Reduce context size with `--n_ctx 1024`
- Use more aggressive quantization (Q4_0)
- Offload layers to GPU if available

**Slow generation**
- Enable GPU offloading with `--n_gpu_layers`
- Use smaller context window
- Consider smaller or more quantized model
