# Ollama Examples

This directory contains Python examples demonstrating Ollama's capabilities for local LLM inference.

## Prerequisites

- Ollama installed and running (`ollama serve`)
- At least one model pulled (e.g., `ollama pull llama2`)
- Python 3.8+ with `ollama` package installed

```bash
pip install ollama
```

## Files

### basic_chat.py

Demonstrates fundamental Ollama usage:
- Simple text generation with `ollama.generate()`
- Chat interface with `ollama.chat()`
- Multi-turn conversations with context

```bash
cd code/ollama_examples
python basic_chat.py
```

### streaming_example.py

Demonstrates streaming capabilities:
- Real-time token-by-token output
- Streaming vs non-streaming performance comparison
- Streaming chat conversations
- Token counting and statistics

```bash
python streaming_example.py
```

### advanced_chatbot.py

A full-featured chatbot implementation:
- `OllamaChatbot` class with history management
- System prompt customization
- Conversation statistics tracking
- Interactive and demo modes

```bash
# Demo mode (predefined conversation)
python advanced_chatbot.py

# Interactive mode
python advanced_chatbot.py -i
```

### custom_modelfile/

Contains custom Modelfile examples for creating specialized models. See the README in that directory for details.

## Quick Start

1. Start Ollama server:
   ```bash
   ollama serve
   ```

2. Pull a model:
   ```bash
   ollama pull llama2
   ```

3. Run an example:
   ```bash
   python basic_chat.py
   ```

## Troubleshooting

**Error: Connection refused**
- Ensure Ollama is running with `ollama serve`

**Error: Model not found**
- Pull the model first with `ollama pull <model_name>`

**Slow responses**
- First inference loads the model into memory
- Subsequent calls are faster
- Use smaller models (7B) for faster responses

## Model Compatibility Note

These examples auto-detect available models from your Ollama installation. For fair comparison with LlamaCPP examples in benchmarking (Week 4), use the same base model:

```bash
# Recommended: Pull llama2:7b for both tools
ollama pull llama2:7b

# LlamaCPP equivalent: download llama-2-7b.Q4_K_M.gguf
```

Both tools use the same underlying GGUF format, ensuring comparable inference quality.
