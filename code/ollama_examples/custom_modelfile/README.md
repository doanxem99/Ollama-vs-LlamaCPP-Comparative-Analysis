# Custom Modelfiles

This directory contains custom Modelfile examples for creating specialized Ollama models.

## What is a Modelfile?

A Modelfile defines a custom model configuration including:
- Base model to use
- Inference parameters (temperature, top_p, etc.)
- System prompt for behavior customization

## Available Modelfiles

### Modelfile.code-assistant

Optimized for programming tasks:
- Temperature: 0.7 (balanced creativity)
- Context: 4096 tokens
- System: Programming expert with code examples

### Modelfile.concise

Optimized for brief, direct answers:
- Temperature: 0.3 (more deterministic)
- Context: 2048 tokens
- System: Concise responses under 100 words

### Modelfile.creative

Optimized for creative writing:
- Temperature: 0.9 (high creativity)
- Context: 4096 tokens
- System: Creative writing with vivid descriptions

## Usage

1. Create a custom model:
   ```bash
   ollama create code-assistant -f Modelfile.code-assistant
   ```

2. Run the custom model:
   ```bash
   ollama run code-assistant "Write a Python function to sort a list"
   ```

3. Use in Python:
   ```python
   import ollama
   response = ollama.generate(model='code-assistant', prompt='...')
   ```

## Parameter Reference

| Parameter | Description | Range |
|-----------|-------------|-------|
| temperature | Creativity/randomness | 0.0-1.0 |
| top_p | Nucleus sampling | 0.0-1.0 |
| top_k | Top-k sampling | 1-100 |
| num_ctx | Context window size | 512-8192 |
| repeat_penalty | Penalize repetition | 1.0-2.0 |

## Customization Tips

- Lower temperature (0.1-0.3) for factual/code tasks
- Higher temperature (0.7-0.9) for creative tasks
- Larger context for long conversations
- System prompts shape model behavior significantly
