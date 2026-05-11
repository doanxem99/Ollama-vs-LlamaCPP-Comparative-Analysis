# Models

This folder is for **GGUF** files used by **llama.cpp** / **llama-cpp-python**.

> Ollama manages its own models separately (you do **not** download GGUF files for Ollama).

## 1) Ollama models (no files in this folder)

- Download a model:
	```bash
	ollama pull llama2:7b
	```
- List local Ollama models:
	```bash
	ollama list
	```
- Try it in the terminal:
	```bash
	ollama run llama2:7b
	```

If you use an Ollama GUI, you still need to pull the model once so it appears in the model dropdown.

## 2) GGUF models for llama.cpp / llama-cpp-python

Put `.gguf` files in this folder, for example:

- `models/llama-2-7b.Q4_K_M.gguf`

Then pass the path into the benchmark scripts (via `--llamacpp-model`) or update the model path inside your notebook.

### Where to download GGUF files

- Hugging Face Hub: search for **"GGUF"** + your base model name (e.g., “Llama 2 7B GGUF”).
- Community mirrors/re-uploads exist; always check the model license and provenance.

### Download options

**Option A — Browser download**

1. Open the model repo on Hugging Face
2. Go to **Files and versions**
3. Download the `.gguf` file you want
4. Place it into this `models/` folder

**Option B — CLI download (recommended for large files)**

```bash
pip install -U huggingface-hub

# Example (matches the Kaggle benchmark notebook):
huggingface-cli download TheBloke/Llama-2-7B-GGUF llama-2-7b.Q4_K_M.gguf \
	--local-dir models \
	--local-dir-use-symlinks False
```

Notes:
- Some models are gated (you must accept terms on Hugging Face and login via `huggingface-cli login`).
- GGUF files are large (GBs). Don’t commit them to git.

### Picking a quantization (rule of thumb)

- CPU-only laptops/desktops: start with `Q4_K_M` (good speed/quality balance).
- More RAM / stronger GPU: try higher quantizations (bigger files, more memory).
- Larger context (`n_ctx`) increases memory usage.

## 3) Baseline used in this project

- Ollama baseline: `llama2:7b`
- llama.cpp baseline (GGUF): `llama-2-7b.Q4_K_M.gguf`

The Kaggle notebook [kaggle_full-benchmark-ollama-llamacpp.ipynb](../kaggle_full-benchmark-ollama-llamacpp.ipynb) downloads that GGUF from:

- `TheBloke/Llama-2-7B-GGUF` (Hugging Face)

If that repo or filename changes over time, update the “Download Models” cell in the notebook accordingly.