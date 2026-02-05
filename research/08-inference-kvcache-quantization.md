# Chapter 12-13: Inference — KV-Cache and Quantization

> LLM101n Community Edition — Research Document 08

These chapters cover the two most important optimization techniques for LLM inference: **KV-cache** (Chapter 12), which eliminates redundant computation during autoregressive generation, and **quantization** (Chapter 13), which reduces model precision to shrink memory footprint and accelerate computation. Together they make it practical to serve and run large language models efficiently.

---

## Table of Contents

1. [Chapter 12: KV-Cache](#chapter-12-kv-cache)
   - [The Autoregressive Generation Bottleneck](#the-autoregressive-generation-bottleneck)
   - [What KV-Cache Is](#what-kv-cache-is)
   - [Why KV-Cache Speeds Up Inference](#why-kv-cache-speeds-up-inference)
   - [Memory Costs and the KV-Cache Formula](#memory-costs-and-the-kv-cache-formula)
   - [Static vs Dynamic Allocation](#static-vs-dynamic-allocation)
   - [PagedAttention and vLLM](#pagedattention-and-vllm)
   - [GQA and MQA for Reducing Cache Size](#gqa-and-mqa-for-reducing-cache-size)
   - [Speculative Decoding](#speculative-decoding)
2. [Chapter 13: Quantization](#chapter-13-quantization)
   - [What Quantization Is](#what-quantization-is)
   - [PTQ vs QAT](#ptq-vs-qat)
   - [Weight-Only vs Activation Quantization](#weight-only-vs-activation-quantization)
   - [Quantization Formats and Methods](#quantization-formats-and-methods)
   - [llama.cpp and GGUF](#llamacpp-and-gguf)
   - [Quality-Performance Tradeoffs](#quality-performance-tradeoffs)
3. [Key Resources with URLs](#key-resources-with-urls)
4. [Implementation Guide](#implementation-guide)
   - [KV-Cache in Transformers](#kv-cache-in-transformers)
   - [llama.cpp Quantized Inference](#llamacpp-quantized-inference)
   - [HuggingFace Quantization API](#huggingface-quantization-api)
   - [Benchmarks and Comparisons](#benchmarks-and-comparisons)
5. [Practical Guide](#practical-guide)
   - [When to Use Which Quantization Method](#when-to-use-which-quantization-method)
   - [Hardware Requirements](#hardware-requirements)
   - [Running Models Locally](#running-models-locally)

---

## Chapter 12: KV-Cache

### The Autoregressive Generation Bottleneck

Transformer-based language models generate text **one token at a time**. At each step, the model takes all previously generated tokens as input, runs a full forward pass through every layer, and produces a probability distribution over the vocabulary for the next token. This is the **autoregressive** nature of generation.

The bottleneck is in the **self-attention mechanism**. For standard multi-head attention, computing attention for a sequence of length `N` requires:

1. Computing query (Q), key (K), and value (V) projections for every token
2. Computing the attention score matrix: `Attention(Q, K, V) = softmax(QK^T / sqrt(d_k)) V`
3. The QK^T multiplication is O(N^2) in sequence length

Without any optimization, generating a sequence of length `N` means performing this O(N^2) computation `N` times (once per generated token), leading to **O(N^3) total compute** for full sequence generation. Critically, most of this work is **redundant**: when generating token `t`, the K and V vectors for tokens 1 through `t-1` are identical to what was computed when generating token `t-1`.

### What KV-Cache Is

The **KV-cache** (key-value cache) stores the key and value tensors computed during previous generation steps so they do not need to be recomputed.

Concretely, at each layer of the transformer, during attention:

- **Keys (K)**: A matrix of shape `[sequence_length, head_dim]` per attention head
- **Values (V)**: A matrix of shape `[sequence_length, head_dim]` per attention head

With KV-caching:

1. **Prefill phase**: Process the entire input prompt. Compute and cache K, V for all input tokens at every layer.
2. **Decode phase**: For each new token generated:
   - Compute Q, K, V **only for the single new token**
   - Append the new K and V to the cached K, V tensors
   - Compute attention using the new Q against the **full** cached K, V
   - Output the next token

The query vector for the new token is of shape `[1, head_dim]`, not `[sequence_length, head_dim]`. The attention computation becomes a vector-matrix multiplication instead of a matrix-matrix multiplication.

### Why KV-Cache Speeds Up Inference

Without KV-cache, generating token `t` requires recomputing K and V for all `t` tokens across all layers — an O(t) operation at each step, totaling **O(N^2)** across the full sequence.

With KV-cache, generating token `t` requires:
- Computing Q, K, V for **1 token** (constant work for the projections)
- Appending to the cache (O(1))
- Attention: new Q (1 token) against cached K, V (t tokens) — O(t) for the dot products, but critically the **linear projections** (the expensive matrix multiplications with model weights) are only computed for the single new token

The total compute across all generation steps drops from **O(N^2) to O(N)** for the projection operations, which dominate the cost. The attention dot products are still O(N) per step (O(N^2) total), but these are cheap memory-bound operations compared to the compute-bound weight matrix multiplications.

In practice, KV-caching provides a **substantial speedup** — even a small 124M parameter model shows measurably faster generation with caching enabled.

### Memory Costs and the KV-Cache Formula

The speedup comes at the cost of **additional memory** to store the cached K and V tensors. The memory formula is:

```
KV-cache memory (bytes) = 2 * num_layers * num_kv_heads * head_dim * sequence_length * bytes_per_element
```

Where:
- `2` accounts for both K and V tensors
- `num_layers` is the number of transformer layers
- `num_kv_heads` is the number of key/value heads (equals `num_attention_heads` for standard MHA)
- `head_dim` is the dimension per head (typically `hidden_size / num_attention_heads`)
- `sequence_length` is the total number of tokens (prompt + generated)
- `bytes_per_element` depends on precision (2 for FP16/BF16, 1 for INT8)

For a batch of requests:

```
Total KV-cache = batch_size * 2 * num_layers * num_kv_heads * head_dim * sequence_length * bytes_per_element
```

**Practical example — Llama 2 7B in FP16:**
- 32 layers, 32 heads, head_dim = 128, FP16 (2 bytes)
- Per token: `2 * 32 * 32 * 128 * 2 = 524,288 bytes = 0.5 MB`
- For 4096 tokens: `0.5 MB * 4096 = ~2 GB`
- For a batch of 8: **~16 GB** just for the KV-cache

This means KV-cache memory can rival or exceed the model weights themselves, especially for long sequences and large batches.

### Static vs Dynamic Allocation

There are two primary strategies for managing KV-cache memory:

**Static Allocation (Pre-allocation):**
- Pre-allocates a fixed-size tensor for the maximum possible sequence length at the start
- When generating, new K/V values are written into slices of the pre-allocated tensor
- **Advantages**: No reallocation overhead; compatible with JIT compilation (e.g., `torch.compile`); predictable memory usage; can be reused across sequences
- **Disadvantages**: Wastes memory if actual sequences are shorter than the maximum; with very large context windows (e.g., 128K tokens), the pre-allocated cache can consume ~8 GB or more even for short prompts; attention computation includes masked (unused) positions

In HuggingFace Transformers, this is `StaticCache`.

**Dynamic Allocation:**
- Grows the cache tensor incrementally as new tokens are generated
- Typically implemented by concatenating new K/V tensors to the existing cache
- **Advantages**: Uses only as much memory as actually needed; flexible for variable-length sequences
- **Disadvantages**: Frequent tensor allocations and copies; incompatible with most JIT optimizations; memory fragmentation over time

In HuggingFace Transformers, this is the default `DynamicCache`.

**Best practice**: Use static allocation for production serving where throughput matters and maximum lengths are known. Use dynamic allocation for experimentation and variable-length workloads.

### PagedAttention and vLLM

**The problem**: In traditional serving systems, KV-cache memory is allocated as contiguous blocks per request. Since request lengths are unknown in advance, systems either over-allocate (wasting 60-80% of KV-cache memory) or under-allocate (causing failures). Memory fragmentation makes it impossible to serve many concurrent requests efficiently.

**PagedAttention** (Kwon et al., 2023) borrows from operating system virtual memory and paging to solve this:

1. The KV-cache is divided into fixed-size **blocks** (pages), each holding K/V for a fixed number of tokens
2. Blocks are allocated **on demand** as the sequence grows, and can be **non-contiguous** in physical memory
3. A page table maps logical positions in the sequence to physical memory blocks
4. Blocks can be **shared** across requests (e.g., for shared system prompts via copy-on-write)
5. When a request finishes, its blocks are immediately returned to the free pool

**Results**: PagedAttention reduces KV-cache memory waste from ~60-70% to less than 4%, enabling 2-4x higher throughput compared to systems like FasterTransformer and Orca.

**vLLM** is the serving engine built around PagedAttention. It is now a major open-source project with broad industry adoption.

- Paper: [Efficient Memory Management for Large Language Model Serving with PagedAttention](https://arxiv.org/abs/2309.06180)
- GitHub: https://github.com/vllm-project/vllm
- Blog: https://blog.vllm.ai/2023/06/20/vllm.html

### GQA and MQA for Reducing Cache Size

Since the KV-cache scales with the number of K/V heads, reducing the number of heads directly reduces cache memory:

**Multi-Head Attention (MHA)** — the standard:
- Each attention head has its own Q, K, V projections
- KV-cache stores `num_heads` independent K and V vectors per layer per token
- Most flexible but most memory-hungry

**Multi-Query Attention (MQA)** (Shazeer, 2019):
- All attention heads share a **single** K and V head
- Each head still has its own Q projection
- KV-cache reduced by a factor of `num_heads` (e.g., 32x for 32-head models)
- Can reduce accuracy slightly due to limited K/V capacity

**Grouped-Query Attention (GQA)** (Ainslie et al., 2023):
- Attention heads are divided into groups; each group shares K and V
- Interpolates between MHA (one group per head) and MQA (one group total)
- Typical configuration: 8 KV heads for 32 query heads (4x cache reduction)
- Achieves quality close to MHA with memory close to MQA

**Adoption**: GQA is now the default attention mechanism in most major LLMs:
- Llama 2/3: 8 KV heads for 32 query heads (4x reduction)
- Mistral/Mixtral: GQA
- Gemma: GQA
- PaLM: MQA

**KV-cache reduction example (Llama 2 7B → Llama 2 7B with GQA)**:
- MHA: 32 KV heads → 2 GB cache for 4096 tokens
- GQA (8 KV heads): → 0.5 GB cache for 4096 tokens

Paper: [GQA: Training Generalized Multi-Query Transformer Models from Multi-Head Checkpoints](https://arxiv.org/abs/2305.13245)

### Speculative Decoding

**The problem**: Autoregressive decoding is inherently sequential — each token requires a full forward pass through the entire model. Modern GPUs are massively parallel but decoding uses only a fraction of their capacity (the process is **memory-bandwidth bound**, not compute-bound).

**Speculative decoding** (Leviathan et al., 2022; Chen et al., 2023) introduces parallelism into the decoding loop:

1. A small, fast **draft model** generates K candidate tokens autoregressively
2. The large **target model** verifies all K candidates in a single forward pass (parallel)
3. The target model accepts the longest prefix of candidates that match its own distribution
4. If `h` tokens are accepted, the target model also generates token `h+1`
5. Repeat from step 1

**Why it works**:
- The draft model is much cheaper to run (e.g., a 100M parameter model drafting for a 70B model)
- Verification is done in parallel (a single forward pass processes all K candidates)
- The output distribution is **mathematically identical** to the target model — no quality loss
- Typical speedup: **2-3x** with no accuracy degradation

**Recent advances (2024-2025)**:
- **EAGLE / EAGLE-3**: Uses a lightweight prediction head attached to the target model's hidden states instead of a separate draft model, improving acceptance rates
- **Speculative Streaming** (Apple): Fuses drafting into the target model by changing the training objective to n-gram prediction, achieving 1.8-3.1x speedups
- **Medusa**: Adds multiple prediction heads to the target model for parallel token speculation
- **Mirror Speculative Decoding**: Breaks the serial barrier further

Key references:
- [Fast Inference from Transformers via Speculative Decoding](https://arxiv.org/abs/2211.17192) (Leviathan et al.)
- [Accelerating Large Language Model Decoding with Speculative Sampling](https://arxiv.org/abs/2302.01318) (Chen et al.)
- [Google Research Blog: Looking Back at Speculative Decoding](https://research.google/blog/looking-back-at-speculative-decoding/)
- [NVIDIA: An Introduction to Speculative Decoding](https://developer.nvidia.com/blog/an-introduction-to-speculative-decoding-for-reducing-latency-in-ai-inference/)

---

## Chapter 13: Quantization

### What Quantization Is

**Quantization** reduces the numerical precision of model parameters (and optionally activations) from high-precision formats (FP32, FP16, BF16) to lower-precision formats (INT8, INT4, or even lower). The core idea: most of the information in model weights can be preserved with far fewer bits.

A typical 7B parameter model in FP16 requires ~14 GB of memory (7 billion * 2 bytes). Quantized to 4-bit, it requires ~3.5 GB — enabling it to run on consumer hardware.

**The basic quantization operation** (for symmetric linear quantization):

```
x_quantized = round(x / scale)
x_dequantized = x_quantized * scale
scale = max(|x|) / (2^(bits-1) - 1)
```

The quantization error is the difference between the original and dequantized values. The goal of quantization algorithms is to minimize this error for the metrics that matter (perplexity, task accuracy).

### PTQ vs QAT

There are two fundamental approaches to quantization:

**Post-Training Quantization (PTQ):**
- Quantizes a model **after** training is complete
- Requires only a small calibration dataset (typically 128-1024 samples)
- No retraining or fine-tuning needed
- Fast: minutes to hours depending on model size
- Works well for large models (7B+) at moderate bit-widths (8-bit, 4-bit)
- Can degrade accuracy for small models or very low bit-widths (2-3 bit)
- Examples: GPTQ, AWQ, SmoothQuant, round-to-nearest (RTN)

**Quantization-Aware Training (QAT):**
- Simulates quantization **during** training or fine-tuning
- Forward pass uses fake-quantized weights; backward pass uses straight-through estimator
- Can recover accuracy lost by PTQ, especially at low bit-widths
- Requires access to training data and compute for fine-tuning
- Slower and more resource-intensive than PTQ
- Can recover up to 96% of accuracy degradation vs PTQ (benchmarked on Llama 3)
- Examples: QLoRA (combines QAT concepts with LoRA), LLM-QAT

**When to choose which**:
- **PTQ**: Default choice for most deployments. Fast, easy, minimal data needed. Start here.
- **QAT**: When PTQ quality is insufficient, especially for small models (<3B) or aggressive quantization (2-3 bit). Worth the extra compute for production models where quality is critical.

### Weight-Only vs Activation Quantization

**Weight-only quantization**:
- Only the model weights are stored in reduced precision
- Activations remain in FP16/BF16 during computation
- Weights are dequantized on-the-fly during matrix multiplication
- Primary benefit: **reduced memory** (model fits in less VRAM/RAM)
- Inference speed improvement comes mainly from reduced memory bandwidth
- Easier to implement with minimal quality loss
- Examples: GPTQ, AWQ, GGUF quantization, bitsandbytes NF4

**Weight + activation quantization (W8A8, W4A4, etc.)**:
- Both weights and activations are quantized
- Enables use of integer arithmetic hardware (INT8 tensor cores)
- Primary benefit: **faster computation** in addition to memory savings
- More challenging because activation distributions have **outliers** that are hard to quantize
- Requires careful handling of outlier channels
- Examples: SmoothQuant (W8A8), LLM.int8() (mixed INT8/FP16)

**The outlier problem**: Activation tensors in LLMs often contain a small number of channels with values 100x larger than the rest. Naively quantizing these activations destroys information. Solutions include:
- **SmoothQuant**: Mathematically migrates quantization difficulty from activations to weights by per-channel scaling
- **LLM.int8()**: Identifies outlier channels and processes them in FP16, while the rest uses INT8

### Quantization Formats and Methods

#### INT8 Quantization

- Maps values to 8-bit integers (-128 to 127 for signed)
- 2x memory reduction vs FP16
- Mature hardware support (INT8 tensor cores on NVIDIA GPUs since Turing/T4)
- **LLM.int8()** (Dettmers et al., 2022): Mixed-precision decomposition — identifies outlier features and keeps them in FP16, quantizes the rest to INT8. No quality degradation for models up to 175B parameters.
- **SmoothQuant** (Xiao et al., 2023): W8A8 quantization that smooths activation outliers by migrating difficulty to weights. Up to 1.56x speedup and 2x memory reduction.

Paper: [LLM.int8(): 8-bit Matrix Multiplication for Transformers at Scale](https://arxiv.org/abs/2208.07339)
Paper: [SmoothQuant: Accurate and Efficient Post-Training Quantization for Large Language Models](https://arxiv.org/abs/2211.10438)

#### INT4 / 4-bit Quantization

- Maps values to 4-bit integers (16 possible values)
- 4x memory reduction vs FP16
- The "sweet spot" for local inference — most 7B models fit in 4-6 GB
- Quality degradation is noticeable but acceptable for many tasks
- Block-wise quantization (quantizing in groups of 32-128 weights with separate scale factors) significantly improves accuracy

#### NF4 (4-bit NormalFloat)

- Introduced in the QLoRA paper (Dettmers et al., 2023)
- Information-theoretically optimal data type for normally distributed weights
- Uses a non-uniform mapping: the 16 quantization levels are placed at quantiles of the normal distribution, since neural network weights tend to be normally distributed
- Achieves better accuracy than uniform INT4 at the same bit-width
- **Double quantization**: The quantization scale factors themselves are quantized (FP32 → FP8), saving an additional ~0.4 bits per parameter

Paper: [QLoRA: Efficient Finetuning of Quantized LLMs](https://arxiv.org/abs/2305.14314)

#### GPTQ

- One-shot weight quantization using approximate second-order (Hessian) information
- Quantizes weights row-by-row, using the inverse Hessian to optimally distribute quantization error
- Can quantize a 175B parameter model in ~4 GPU-hours to 3-4 bits
- GPU-optimized: designed for fast GPU inference with custom CUDA kernels
- Well-suited for GPU serving workloads
- Typically uses a calibration set of 128 samples

Paper: [GPTQ: Accurate Post-Training Quantization for Generative Pre-trained Transformers](https://arxiv.org/abs/2210.17323) (Frantar et al., ICLR 2023)
GitHub: https://github.com/IST-DASLab/gptq

#### AWQ (Activation-aware Weight Quantization)

- Identifies **salient weight channels** by observing activation magnitudes (not weight magnitudes)
- Only ~1% of weights are truly critical; protecting these dramatically reduces quantization error
- Applies per-channel scaling to protect salient weights before quantization
- Hardware-friendly: no mixed-precision or special kernels needed
- Does not require backpropagation — faster quantization than GPTQ
- Generally achieves better accuracy than GPTQ at the same bit-width
- **MLSys 2024 Best Paper Award**

Paper: [AWQ: Activation-aware Weight Quantization for LLM Compression and Acceleration](https://arxiv.org/abs/2306.00978) (Lin et al.)
GitHub: https://github.com/mit-han-lab/llm-awq

#### GGUF / GGML

- **GGUF** (GPT-Generated Unified Format): A file format for storing quantized models, developed for llama.cpp
- Successor to the older GGML format
- Designed for **CPU inference** and Apple Silicon, with optional GPU offloading
- Supports a wide range of quantization types designated by names like `Q4_K_M`, `Q5_K_M`, `Q8_0`:
  - `Q4_0`: Basic 4-bit quantization (round-to-nearest in groups of 32)
  - `Q4_K_M`: 4-bit with k-quants (mixed precision for attention/FFN layers), medium quality
  - `Q5_K_M`: 5-bit k-quants, higher quality
  - `Q6_K`: 6-bit k-quants, near-FP16 quality
  - `Q8_0`: 8-bit quantization
  - `IQ` variants: Importance-based quantization for even lower bits (2-3 bit)
- Supports 40+ model architectures including Llama, Mistral, Phi, Qwen, Falcon
- The de facto standard for local/consumer LLM deployment

### llama.cpp and GGUF

**llama.cpp** is the foundational project for running LLMs locally on consumer hardware.

- Created by Georgi Gerganov in March 2023
- Pure C/C++ implementation of LLM inference — no Python dependencies
- Supports CPU (x86, ARM), Apple Metal, NVIDIA CUDA, AMD ROCm, Vulkan
- Implements its own quantization: supports 1.5-bit through 8-bit integer quantization
- Models must be in GGUF format (convert from other formats with provided Python scripts)
- Features an OpenAI-compatible API server (`llama-server`)

GitHub: https://github.com/ggml-org/llama.cpp

**Typical workflow:**

```bash
# Convert a HuggingFace model to GGUF
python convert_hf_to_gguf.py ./model-dir --outfile model.gguf

# Quantize to Q4_K_M
./llama-quantize model.gguf model-Q4_K_M.gguf Q4_K_M

# Run inference
./llama-cli -m model-Q4_K_M.gguf -p "Once upon a time"

# Or start an API server
./llama-server -m model-Q4_K_M.gguf --port 8080
```

**Recommended quantization levels:**
- **Q4_K_M**: Best balance of quality and size for most use cases
- **Q5_K_M**: Higher quality, recommended for production or quality-sensitive applications
- **Q8_0**: Near-original quality, 2x memory reduction
- **Q3_K_M / IQ3**: For very memory-constrained environments (some quality loss)
- **Q2_K / IQ2**: Extreme compression (noticeable quality loss)

### Quality-Performance Tradeoffs

The relationship between bit-width and quality is not linear. Key findings from benchmarks:

| Quantization | Memory (7B model) | Perplexity Impact | Throughput | Best For |
|---|---|---|---|---|
| FP16 | ~14 GB | Baseline | Baseline | Training, reference |
| INT8 / Q8_0 | ~7 GB | Negligible (<0.1%) | ~1.5x | When quality is paramount |
| Q5_K_M | ~5 GB | Very small (~0.5%) | ~2x | Production serving |
| Q4_K_M | ~4 GB | Small (~1-2%) | ~2.5x | Local inference, good default |
| Q3_K_M | ~3 GB | Moderate (~3-5%) | ~3x | Memory-constrained |
| Q2_K | ~2.5 GB | Significant (~10%+) | ~3.5x | Experimental only |

**Key insights:**
- Going from FP16 to 4-bit is often nearly "free" in terms of practical quality
- The drop from 4-bit to 3-bit is much steeper than from 8-bit to 4-bit
- Larger models quantize better: a 70B model at 4-bit often outperforms a 7B model at FP16
- Task-specific evaluation matters more than perplexity — some tasks are more sensitive to quantization

---

## Key Resources with URLs

### KV-Cache Resources

| Resource | URL | Description |
|---|---|---|
| Sebastian Raschka — KV Cache from Scratch | https://magazine.sebastianraschka.com/p/coding-the-kv-cache-in-llms | Step-by-step tutorial implementing KV-cache in Python from scratch with clear code |
| HuggingFace — KV Cache Strategies | https://huggingface.co/docs/transformers/en/kv_cache | Official docs covering StaticCache, DynamicCache, sliding window, and other strategies |
| Neptune.ai — Transformers KV Caching Explained | https://neptune.ai/blog/transformers-key-value-caching | Conceptual explanation with diagrams |
| NVIDIA — Mastering LLM Techniques: Inference Optimization | https://developer.nvidia.com/blog/mastering-llm-techniques-inference-optimization/ | Comprehensive overview including KV-cache, batching, and parallelism |
| Joao Lages — KV Caching Explained (Medium) | https://medium.com/@joaolages/kv-caching-explained-276520203249 | Concise visual explanation |
| HuggingFace — KV Cache Quantization Blog | https://huggingface.co/blog/kv-cache-quantization | Quantizing KV-cache itself for longer contexts |
| Rohan Paul — KV Caching Comprehensive Review | https://www.rohan-paul.com/p/kv-caching-in-llm-inference-a-comprehensive | In-depth review of KV-caching and optimization techniques |

### PagedAttention / vLLM

| Resource | URL | Description |
|---|---|---|
| PagedAttention Paper | https://arxiv.org/abs/2309.06180 | Original paper (SOSP 2023) |
| vLLM Blog Post | https://blog.vllm.ai/2023/06/20/vllm.html | Accessible introduction to vLLM and PagedAttention |
| vLLM GitHub | https://github.com/vllm-project/vllm | Source code and documentation |
| Micah Lerner — Paper Walkthrough | https://www.micahlerner.com/2024/01/11/efficient-memory-management-for-large-language-model-serving-with-pagedattention.html | Detailed paper walkthrough |

### Speculative Decoding

| Resource | URL | Description |
|---|---|---|
| Google Research Blog | https://research.google/blog/looking-back-at-speculative-decoding/ | Overview and retrospective |
| NVIDIA Technical Blog | https://developer.nvidia.com/blog/an-introduction-to-speculative-decoding-for-reducing-latency-in-ai-inference/ | Introduction with implementation details |
| Original Paper (Leviathan et al.) | https://arxiv.org/abs/2211.17192 | Fast Inference from Transformers via Speculative Decoding |
| Speculative Sampling (Chen et al.) | https://arxiv.org/abs/2302.01318 | Accelerating LLM Decoding with Speculative Sampling |

### GQA / MQA

| Resource | URL | Description |
|---|---|---|
| GQA Paper | https://arxiv.org/abs/2305.13245 | GQA: Training Generalized Multi-Query Transformer Models |
| IBM — What is Grouped Query Attention | https://www.ibm.com/think/topics/grouped-query-attention | Accessible overview |
| PyImageSearch — KV Cache Optimization with GQA | https://pyimagesearch.com/2025/10/06/introduction-to-kv-cache-optimization-using-grouped-query-attention/ | Tutorial with code |
| NVIDIA TensorRT-LLM — MHA/MQA/GQA | https://nvidia.github.io/TensorRT-LLM/advanced/gpt-attention.html | Implementation in TensorRT-LLM |

### Quantization Papers

| Resource | URL | Description |
|---|---|---|
| GPTQ Paper | https://arxiv.org/abs/2210.17323 | Accurate Post-Training Quantization (ICLR 2023) |
| GPTQ GitHub | https://github.com/IST-DASLab/gptq | Official implementation |
| AWQ Paper | https://arxiv.org/abs/2306.00978 | Activation-aware Weight Quantization (MLSys 2024 Best Paper) |
| AWQ GitHub | https://github.com/mit-han-lab/llm-awq | Official implementation |
| QLoRA Paper | https://arxiv.org/abs/2305.14314 | NF4 quantization and efficient finetuning |
| LLM.int8() Paper | https://arxiv.org/abs/2208.07339 | 8-bit mixed-precision decomposition |
| SmoothQuant Paper | https://arxiv.org/abs/2211.10438 | W8A8 post-training quantization (ICML 2023) |
| SmoothQuant GitHub | https://github.com/mit-han-lab/smoothquant | Official implementation |

### Tim Dettmers / bitsandbytes

| Resource | URL | Description |
|---|---|---|
| Tim Dettmers Blog — LLM.int8() | https://timdettmers.com/2022/08/17/llm-int8-and-emergent-features/ | Blog post on 8-bit quantization and emergent features |
| bitsandbytes PyPI | https://pypi.org/project/bitsandbytes/ | The library for 4-bit and 8-bit quantization |
| HuggingFace — Gentle Intro to 8-bit | https://huggingface.co/blog/hf-bitsandbytes-integration | Tutorial on bitsandbytes integration |
| HuggingFace — 4-bit with bitsandbytes | https://huggingface.co/blog/4bit-transformers-bitsandbytes | QLoRA / NF4 integration guide |

### HuggingFace Quantization Docs

| Resource | URL | Description |
|---|---|---|
| Quantization Overview | https://huggingface.co/docs/transformers/en/main_classes/quantization | Main quantization documentation |
| Selecting a Method | https://huggingface.co/docs/transformers/en/quantization/selecting | Decision guide for choosing a method |
| bitsandbytes Guide | https://huggingface.co/docs/transformers/en/quantization/bitsandbytes | bitsandbytes-specific docs |
| GPTQ Guide | https://huggingface.co/docs/transformers/en/quantization/gptq | GPTQ-specific docs |
| Overview Blog Post | https://huggingface.co/blog/overview-quantization-transformers | Blog overview of all supported methods |

### llama.cpp / Local Inference

| Resource | URL | Description |
|---|---|---|
| llama.cpp GitHub | https://github.com/ggml-org/llama.cpp | Source code and documentation |
| Ollama | https://ollama.com | User-friendly local LLM runner built on llama.cpp |
| LM Studio | https://lmstudio.ai | GUI application for local LLM inference |
| Karpathy — llama2.c | https://github.com/karpathy/llama2.c | Minimal C implementation of Llama 2 inference (educational) |
| Andrew Chan — Fast LLM Inference From Scratch | https://andrewkchan.dev/posts/yalm.html | Detailed walkthrough building an inference engine |

---

## Implementation Guide

### KV-Cache in Transformers

**Basic usage with HuggingFace Transformers** (KV-cache is enabled by default):

```python
from transformers import AutoModelForCausalLM, AutoTokenizer

model = AutoModelForCausalLM.from_pretrained("meta-llama/Llama-2-7b-hf")
tokenizer = AutoTokenizer.from_pretrained("meta-llama/Llama-2-7b-hf")

inputs = tokenizer("The quick brown fox", return_tensors="pt")

# generate() uses KV-cache internally by default
outputs = model.generate(**inputs, max_new_tokens=50, use_cache=True)
print(tokenizer.decode(outputs[0]))
```

**Manual KV-cache management** (for understanding what happens under the hood):

```python
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

model = AutoModelForCausalLM.from_pretrained("meta-llama/Llama-2-7b-hf")
tokenizer = AutoTokenizer.from_pretrained("meta-llama/Llama-2-7b-hf")

# Prefill: process the prompt
input_ids = tokenizer("The quick brown fox", return_tensors="pt").input_ids
outputs = model(input_ids, use_cache=True)
past_key_values = outputs.past_key_values  # Tuple of (key, value) per layer
next_token_logits = outputs.logits[:, -1, :]

# Decode: generate one token at a time, reusing the cache
for _ in range(50):
    next_token = torch.argmax(next_token_logits, dim=-1, keepdim=True)
    outputs = model(next_token, past_key_values=past_key_values, use_cache=True)
    past_key_values = outputs.past_key_values  # Updated cache
    next_token_logits = outputs.logits[:, -1, :]
```

**Using StaticCache for torch.compile optimization:**

```python
from transformers import AutoModelForCausalLM, AutoTokenizer, StaticCache

model = AutoModelForCausalLM.from_pretrained("meta-llama/Llama-2-7b-hf")
model = torch.compile(model, mode="reduce-overhead")

# Create a static cache with fixed maximum size
cache = StaticCache(
    config=model.config,
    max_batch_size=1,
    max_cache_len=4096,
    dtype=torch.float16,
)
```

**Cache strategies available in HuggingFace Transformers:**
- `DynamicCache`: Default, grows as needed
- `StaticCache`: Pre-allocated, JIT-compatible
- `SlidingWindowCache`: Fixed-size window for models like Mistral
- `QuantizedCache`: KV-cache itself stored in INT8/INT4 for memory savings
- `OffloadedCache`: Offloads KV-cache layers to CPU

Documentation: https://huggingface.co/docs/transformers/en/kv_cache

### llama.cpp Quantized Inference

**Installation and setup:**

```bash
# Clone and build
git clone https://github.com/ggml-org/llama.cpp
cd llama.cpp
cmake -B build
cmake --build build --config Release

# For CUDA support
cmake -B build -DGGML_CUDA=ON
cmake --build build --config Release
```

**Download a pre-quantized GGUF model:**

```bash
# Many models are available pre-quantized on HuggingFace
# Example: download a Q4_K_M quantized Llama model
# (Use huggingface-cli or wget from a model repo)
huggingface-cli download TheBloke/Llama-2-7B-GGUF llama-2-7b.Q4_K_M.gguf
```

**Quantize a model yourself:**

```bash
# Step 1: Convert HuggingFace model to GGUF (FP16)
python convert_hf_to_gguf.py /path/to/hf-model --outfile model-f16.gguf

# Step 2: Quantize to desired format
./build/bin/llama-quantize model-f16.gguf model-Q4_K_M.gguf Q4_K_M

# Available quantization types:
# Q2_K, Q3_K_S, Q3_K_M, Q3_K_L, Q4_0, Q4_K_S, Q4_K_M,
# Q5_0, Q5_K_S, Q5_K_M, Q6_K, Q8_0, F16, F32
# IQ1_S, IQ2_XXS, IQ2_XS, IQ2_S, IQ3_XXS, IQ3_XS, IQ4_NL
```

**Run inference:**

```bash
# Interactive chat
./build/bin/llama-cli -m model-Q4_K_M.gguf \
    --interactive \
    -n 256 \
    --ctx-size 4096

# OpenAI-compatible API server
./build/bin/llama-server -m model-Q4_K_M.gguf \
    --port 8080 \
    --ctx-size 4096 \
    -ngl 99  # Number of layers to offload to GPU
```

### HuggingFace Quantization API

**bitsandbytes 4-bit quantization (NF4):**

```python
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
import torch

# Configure 4-bit quantization
bnb_config = BitsAndBytesConfig(
    load_in_4bit=True,
    bnb_4bit_quant_type="nf4",           # NF4 data type
    bnb_4bit_compute_dtype=torch.bfloat16, # Compute in BF16
    bnb_4bit_use_double_quant=True,        # Double quantization
)

model = AutoModelForCausalLM.from_pretrained(
    "meta-llama/Llama-2-7b-hf",
    quantization_config=bnb_config,
    device_map="auto",
)
tokenizer = AutoTokenizer.from_pretrained("meta-llama/Llama-2-7b-hf")

# Use normally — quantization is transparent
inputs = tokenizer("Hello, world!", return_tensors="pt").to("cuda")
outputs = model.generate(**inputs, max_new_tokens=50)
print(tokenizer.decode(outputs[0]))
```

**bitsandbytes 8-bit quantization:**

```python
model = AutoModelForCausalLM.from_pretrained(
    "meta-llama/Llama-2-7b-hf",
    load_in_8bit=True,
    device_map="auto",
)
```

**GPTQ quantization (using GPTQModel):**

```python
from transformers import AutoModelForCausalLM, AutoTokenizer, GPTQConfig

# Quantize a model with GPTQ
gptq_config = GPTQConfig(
    bits=4,
    dataset="c4",          # Calibration dataset
    group_size=128,         # Quantize in groups of 128 weights
)

model = AutoModelForCausalLM.from_pretrained(
    "meta-llama/Llama-2-7b-hf",
    quantization_config=gptq_config,
    device_map="auto",
)

# Save the quantized model
model.save_pretrained("llama-2-7b-gptq-4bit")

# Load a pre-quantized GPTQ model
model = AutoModelForCausalLM.from_pretrained(
    "TheBloke/Llama-2-7B-GPTQ",
    device_map="auto",
)
```

**AWQ quantization:**

```python
from transformers import AutoModelForCausalLM, AwqConfig

# Load a pre-quantized AWQ model
model = AutoModelForCausalLM.from_pretrained(
    "TheBloke/Llama-2-7B-AWQ",
    device_map="auto",
)

# Or quantize with AWQ config
awq_config = AwqConfig(
    bits=4,
    group_size=128,
    zero_point=True,
    version="gemm",         # or "gemv" for smaller batch sizes
)
```

### Benchmarks and Comparisons

Summary of typical inference throughput on consumer hardware (single GPU):

| Method | GPU | Model | Tokens/sec | Memory |
|---|---|---|---|---|
| FP16 | RTX 4090 (24GB) | Llama 2 7B | ~80 | ~14 GB |
| GPTQ 4-bit | RTX 4090 (24GB) | Llama 2 7B | ~120 | ~4 GB |
| AWQ 4-bit | RTX 4090 (24GB) | Llama 2 7B | ~130 | ~4 GB |
| GGUF Q4_K_M | RTX 4090 (24GB) | Llama 2 7B | ~100 | ~4 GB |
| GGUF Q4_K_M | M2 Pro (16GB) | Llama 2 7B | ~25 | ~4 GB |
| GGUF Q4_K_M | CPU only (64GB) | Llama 2 7B | ~8 | ~4 GB |

Note: These are approximate figures and vary with prompt length, generation length, batch size, and specific hardware configuration. Always benchmark for your specific use case.

For comprehensive and up-to-date benchmarks:
- vLLM benchmarks with quantization: https://docs.jarvislabs.ai/blog/vllm-quantization-complete-guide-benchmarks
- Local AI Zone quantization guide: https://local-ai-zone.github.io/guides/what-is-ai-quantization-q4-k-m-q8-gguf-guide-2025.html

---

## Practical Guide

### When to Use Which Quantization Method

**Decision tree:**

1. **Running on CPU or Apple Silicon without a dedicated GPU?**
   - Use **GGUF** (via llama.cpp, Ollama, or LM Studio)
   - Recommended: Q4_K_M for balance, Q5_K_M for quality

2. **Serving on NVIDIA GPU with maximum throughput?**
   - Use **AWQ** with vLLM or TensorRT-LLM
   - AWQ provides the best accuracy-speed tradeoff on GPU
   - If AWQ is not available for your model, use **GPTQ**

3. **Quick experimentation with HuggingFace?**
   - Use **bitsandbytes** (NF4 4-bit or INT8)
   - Easiest to set up — just add `load_in_4bit=True`
   - Good for prototyping, not optimal for production throughput

4. **Fine-tuning a quantized model?**
   - Use **QLoRA** (bitsandbytes NF4 + LoRA adapters)
   - 4-bit base model + 16-bit LoRA adapters

5. **Maximum quality with some memory savings?**
   - Use **INT8** (LLM.int8() via bitsandbytes or SmoothQuant)
   - Negligible quality loss, 2x memory reduction

6. **Extreme compression for edge devices?**
   - Use **GGUF IQ2/IQ3** variants or GPTQ 2-3 bit
   - Expect noticeable quality loss; evaluate carefully

**Format summary:**

| Method | Precision | Hardware | Ecosystem | Best For |
|---|---|---|---|---|
| GGUF | 2-8 bit | CPU, Apple Silicon, GPU offload | llama.cpp, Ollama, LM Studio | Local/consumer inference |
| GPTQ | 2-8 bit | NVIDIA GPU | HuggingFace, vLLM, TGI | GPU serving |
| AWQ | 4 bit | NVIDIA GPU | HuggingFace, vLLM, TGI | GPU serving (best quality) |
| bitsandbytes | 4/8 bit | NVIDIA GPU | HuggingFace | Easy integration, fine-tuning |
| SmoothQuant | 8 bit (W8A8) | GPU | Various | Activation quantization |

### Hardware Requirements

**Minimum requirements by model size (4-bit quantized):**

| Model Size | RAM/VRAM Needed | Example Hardware |
|---|---|---|
| 1-3B | 2-3 GB | Any modern laptop, Raspberry Pi 5 |
| 7-8B | 4-6 GB | Laptop with 8GB RAM, RTX 3060 (12GB) |
| 13-14B | 8-10 GB | Laptop with 16GB RAM, RTX 4070 (12GB) |
| 30-34B | 18-22 GB | Mac with 32GB, RTX 4090 (24GB) |
| 70B | 35-45 GB | Mac with 64GB, 2x RTX 4090, A100 (80GB) |
| 70B (Q2) | 25-30 GB | RTX 4090 (24GB) with partial CPU offload |

**GPU recommendations:**
- **Budget**: RTX 4060 Ti 16GB (~$400) — runs 7-13B models
- **Mid-range**: RTX 4090 24GB (~$1600) — runs up to 30B models
- **Professional**: A100 80GB / H100 — runs 70B+ models
- **Apple Silicon**: M2/M3/M4 Pro/Max with 32-96GB unified memory — excellent for local inference

**Key insight**: Memory bandwidth is often more important than raw compute for inference. Apple Silicon's unified memory architecture provides surprisingly good inference performance despite lower raw FLOPS, because the memory bandwidth per dollar is competitive.

### Running Models Locally

#### Ollama

The simplest way to run LLMs locally. Built on llama.cpp.

```bash
# Install (macOS/Linux)
curl -fsSL https://ollama.com/install.sh | sh

# Run a model (automatically downloads GGUF)
ollama run llama3.2        # 3B model
ollama run llama3.1:8b     # 8B model
ollama run llama3.1:70b    # 70B model (needs ~40GB RAM)
ollama run qwen2.5:7b      # Qwen 2.5 7B

# Use as an API
curl http://localhost:11434/api/generate -d '{
  "model": "llama3.1:8b",
  "prompt": "Explain KV-cache in one paragraph"
}'

# List available models
ollama list
```

Website: https://ollama.com

#### LM Studio

GUI application for discovering, downloading, and running models.

- Download from https://lmstudio.ai
- Browse and search models from HuggingFace
- Automatic GGUF detection and quantization selection
- Built-in chat interface
- Local API server (OpenAI-compatible)
- Supports Vulkan for AMD GPUs (often faster than Ollama for non-NVIDIA hardware)

#### llama.cpp (Direct)

Maximum control and performance.

```bash
# Build with GPU support
git clone https://github.com/ggml-org/llama.cpp && cd llama.cpp
cmake -B build -DGGML_CUDA=ON  # or -DGGML_METAL=ON for macOS
cmake --build build --config Release -j

# Download a model
huggingface-cli download bartowski/Llama-3.1-8B-Instruct-GGUF \
    Llama-3.1-8B-Instruct-Q4_K_M.gguf

# Run chat
./build/bin/llama-cli \
    -m Llama-3.1-8B-Instruct-Q4_K_M.gguf \
    --chat-template llama3 \
    -ngl 99 \
    --interactive

# Run as OpenAI-compatible server
./build/bin/llama-server \
    -m Llama-3.1-8B-Instruct-Q4_K_M.gguf \
    -ngl 99 \
    --port 8080
```

#### vLLM (Production GPU Serving)

For high-throughput GPU serving with PagedAttention.

```bash
pip install vllm

# Serve a model with AWQ quantization
vllm serve TheBloke/Llama-2-7B-AWQ --quantization awq

# Or serve with GPTQ
vllm serve TheBloke/Llama-2-7B-GPTQ --quantization gptq

# Serve a full-precision model (vLLM handles KV-cache management via PagedAttention)
vllm serve meta-llama/Llama-2-7b-hf
```

GitHub: https://github.com/vllm-project/vllm

---

## Summary

**Chapter 12 — KV-Cache:**
- Autoregressive generation without caching has O(N^2) redundant computation in the linear projections
- KV-cache stores key/value tensors from previous steps, reducing per-step projection work to O(1)
- Memory cost scales with: `2 * layers * kv_heads * head_dim * seq_len * precision`
- Static allocation enables JIT optimization; dynamic allocation is more flexible
- PagedAttention (vLLM) manages cache memory like OS virtual memory, reducing waste from ~70% to <4%
- GQA/MQA reduce the number of KV heads, directly shrinking cache size (4x reduction typical)
- Speculative decoding parallelizes the inherently sequential decode loop for 2-3x speedups

**Chapter 13 — Quantization:**
- Reduces precision from FP16 (2 bytes) to INT8 (1 byte) or INT4 (0.5 bytes) per parameter
- PTQ is fast and sufficient for most cases; QAT recovers accuracy for aggressive quantization
- Weight-only quantization reduces memory; W+A quantization also accelerates compute
- GPTQ: GPU-optimized PTQ using second-order information
- AWQ: Activation-aware protection of salient weights (best quality at 4-bit on GPU)
- GGUF: File format for llama.cpp ecosystem, optimized for CPU and Apple Silicon
- NF4: Information-optimal 4-bit type for normally distributed weights (used in QLoRA)
- 4-bit quantization is the practical sweet spot: ~4x compression with minimal quality loss

**The combined picture**: In a typical production setup, KV-cache with PagedAttention handles memory-efficient serving of many concurrent requests, while quantization (AWQ or GPTQ for GPU, GGUF for CPU) reduces the model footprint to fit on available hardware. GQA further reduces KV-cache overhead, and speculative decoding can reduce latency for interactive use cases.
