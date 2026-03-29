# Theoretical Background

## Large Language Models Overview

### What are Large Language Models?

Large Language Models (LLMs) are advanced neural networks trained on vast amounts of text data to understand and generate human-like text. They can perform various tasks such as:
- Text generation and completion
- Question answering
- Translation
- Summarization
- Code generation
- And many more natural language tasks

### Transformer Architecture

LLMs are built on the **transformer architecture**, introduced by Vaswani et al. in 2017 in the paper "Attention is All You Need." The key components include:

**Self-Attention Mechanism:**
- Allows the model to weigh the importance of different words in context
- Enables the model to capture long-range dependencies
- Computes relationships between all words in a sequence

**Multi-Head Attention:**
- Enables the model to focus on different aspects simultaneously
- Multiple attention mechanisms running in parallel
- Each "head" learns different relationships

**Feed-Forward Networks:**
- Process information at each layer
- Applied to each position independently
- Adds non-linear transformations

**Positional Encoding:**
- Maintains word order information
- Since attention is position-agnostic, positional encoding is added
- Allows model to understand sequence order

### Model Parameters and Scale

Modern LLMs contain billions of parameters (weights and biases):

| Size Category | Parameters | Examples | RAM Needed (FP16) |
|--------------|------------|----------|-------------------|
| Small | 7B | LLaMA 2 7B, Mistral 7B | ~14GB |
| Medium | 13B-30B | LLaMA 2 13B | ~26GB |
| Large | 70B+ | LLaMA 2 70B | ~140GB |

**Note:** These are approximate values for full-precision (FP16) models. Quantization significantly reduces memory requirements.

---

## LLM Inference Process

### Inference Pipeline

The inference process consists of several stages:

#### 1. Model Loading
- Load model weights from disk into memory (RAM or VRAM)
- Typically the slowest part of the process
- Memory requirements depend on model size and quantization

#### 2. Tokenization
- Convert input text into numerical tokens
- Each token represents a piece of text (word, subword, or character)
- Example: "Hello world" → [15339, 1526]

#### 3. Forward Pass
- Process tokens through neural network layers
- Compute attention scores and transformations
- Most computationally intensive part

#### 4. Token Generation (Autoregressive)
- Generate output tokens one at a time
- Each new token is based on all previous tokens
- Continues until stop condition (max length, end token, etc.)

#### 5. Decoding
- Convert output tokens back to human-readable text
- Example: [15339, 1526] → "Hello world"

### Key-Value (KV) Cache

To improve efficiency, modern inference engines use **KV caching**:

**Purpose:**
- Stores intermediate computations from previous tokens
- Reduces redundant calculations during generation
- Significantly speeds up multi-token generation

**Trade-off:**
- Trades memory for speed
- Larger context = more memory for KV cache
- Critical for long conversations or documents

**Example:**
```
Without KV cache: Re-compute attention for all previous tokens
With KV cache: Only compute attention for new token
Speed improvement: 3-10x faster
```

---

## Model Quantization

### What is Quantization?

Quantization reduces the precision of model weights to decrease memory usage and improve inference speed.

**Original Precision:**
- FP32 (32-bit floating point): Full precision, largest size
- FP16 (16-bit floating point): Half precision, commonly used

**Quantized Precision:**
- INT8 (8-bit integer)
- INT4 (4-bit integer)
- Mixed precision (different layers use different precisions)

### Quantization Methods

Common quantization levels in GGUF format:

#### Q4_0 (4-bit, Type 0)
- **Compression:** ~4× smaller than FP16
- **Speed:** Fastest inference
- **Quality:** Noticeable quality loss for some tasks
- **Use case:** Maximum speed, resource-constrained environments

#### Q4_K_M (4-bit, K-quant, Medium)
- **Compression:** ~4× smaller
- **Speed:** Very fast
- **Quality:** Better than Q4_0, good balance
- **Use case:** Recommended for most users

#### Q5_0 (5-bit, Type 0)
- **Compression:** ~3.2× smaller
- **Speed:** Fast
- **Quality:** Minimal quality loss
- **Use case:** Good balance between size and quality

#### Q5_K_M (5-bit, K-quant, Medium)
- **Compression:** ~3.2× smaller
- **Speed:** Fast
- **Quality:** Excellent quality
- **Use case:** When quality is more important than speed

#### Q8_0 (8-bit)
- **Compression:** ~2× smaller
- **Speed:** Slower than 4-bit/5-bit
- **Quality:** Nearly identical to FP16
- **Use case:** Maximum quality while still gaining compression

### Quality vs Performance Trade-offs

```
Higher Bits (Q8) ←────────────────────→ Lower Bits (Q4)
Better Quality                         Faster Speed
Larger Size                           Smaller Size
More Memory                           Less Memory
```

**General Recommendations:**
- **Q4_K_M**: Best for most users (good balance)
- **Q5_K_M**: If you have more RAM and want better quality
- **Q8_0**: If you need maximum quality
- **Q4_0**: If you're extremely limited on RAM/storage

---

## GGML and GGUF Formats

### GGML (GPT-Generated Model Language)

**Background:**
- Original format developed by Georgi Gerganov for llama.cpp
- Designed for efficient CPU inference
- Supports various quantization schemes

**Features:**
- Single-file format (model + metadata)
- Optimized for CPU execution
- Memory-mapped file loading
- Cross-platform compatibility

### GGUF (GGML Universal Format)

**Background:**
- Successor to GGML (introduced 2023)
- More extensible and future-proof
- Now the standard format for llama.cpp

**Improvements over GGML:**
- Better metadata structure
- Improved extensibility for new features
- More flexible architecture support
- Better tokenizer integration

**File Structure:**
```
GGUF File
├── Header (version, metadata)
├── Metadata (model info, hyperparameters)
├── Tokenizer data
└── Tensor data (model weights)
```

**Why Single File?**
- Easy distribution and deployment
- No missing dependencies
- Simplified model management
- Self-contained with all necessary information

---

## Hardware Acceleration

### CPU Inference

**Advantages:**
- Universal availability (every computer has a CPU)
- Large RAM capacity (typically 8-128GB)
- Lower power consumption
- No special drivers needed

**Optimization Techniques:**
- **SIMD Instructions**: AVX, AVX2, AVX-512 for vectorized operations
- **Multi-threading**: Utilize multiple CPU cores
- **Quantization**: Reduce precision for faster computation
- **Cache optimization**: Improve memory access patterns

**Performance:**
- 7B model (Q4): 5-15 tokens/second on modern CPU
- Sufficient for many use cases
- Better for smaller models

### GPU Acceleration

**Advantages:**
- Much faster matrix operations (GPUs designed for this)
- Massive parallel processing capabilities
- Better for larger models
- Can handle higher batch sizes

**Common GPU APIs:**
- **CUDA** (NVIDIA): Most widely supported, best performance
- **Metal** (Apple Silicon): Native on M1/M2/M3 Macs
- **OpenCL** (cross-platform): Universal but less optimized
- **Vulkan** (cross-platform): Modern graphics API, growing support

**Performance:**
- 7B model (Q4): 30-100+ tokens/second on mid-range GPU
- Essential for 13B+ models
- Much better for batch processing

**Memory Considerations:**
- GPU VRAM is limited (8-24GB typical)
- Model must fit in VRAM for GPU inference
- Can offload layers to CPU if VRAM insufficient

---

## Performance Metrics

Understanding key metrics for evaluating LLM inference:

### Tokens per Second (TPS)
- Number of tokens generated per second
- Primary metric for generation speed
- Affected by: model size, quantization, hardware, batch size

### Time to First Token (TTFT)
- Latency before first output token appears
- Important for interactive applications
- Represents prompt processing time

### Throughput
- Total number of tokens processed per second
- Includes both input and output tokens
- Relevant for batch processing

### Memory Usage
- RAM/VRAM consumed during inference
- Includes model weights + KV cache + overhead
- Critical for resource planning

### Load Time
- Time to load model from disk into memory
- One-time cost at startup
- Depends on model size and storage speed

---

## Why Local Inference?

### Benefits of Running LLMs Locally

**Privacy:**
- Data never leaves your machine
- No external API calls
- Complete control over your data

**Cost:**
- No per-token pricing
- One-time hardware investment
- Unlimited usage

**Latency:**
- No network round-trip
- Faster response times
- Better for real-time applications

**Availability:**
- Works offline
- No dependency on external services
- No rate limits

**Customization:**
- Full control over models and parameters
- Can fine-tune for specific tasks
- Experiment freely

### Challenges

**Hardware Requirements:**
- Need sufficient RAM/VRAM
- Slower than cloud GPUs on consumer hardware

**Setup Complexity:**
- Requires technical knowledge
- Model management
- Troubleshooting issues

**Model Limitations:**
- Smaller models than cloud services
- Less capable than GPT-4, Claude, etc.
- Regular updates needed

---

## Conclusion

Understanding these theoretical foundations is essential for effectively using Ollama and LlamaCPP. Key takeaways:

1. **LLMs are computationally demanding** - optimization is crucial
2. **Quantization enables local inference** - acceptable quality with 4× less memory
3. **Different trade-offs exist** - speed vs quality vs memory
4. **Hardware matters** - CPU vs GPU dramatically affects performance
5. **Local inference offers unique benefits** - privacy, cost, control

The next chapters will show how Ollama and LlamaCPP implement these concepts in practice.
