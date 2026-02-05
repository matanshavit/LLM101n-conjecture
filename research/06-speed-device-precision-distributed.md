# Need for Speed: Device, Precision, Distributed (Chapters 08-10)

Research document covering LLM101n Chapters 08 (Device), 09 (Precision), and 10 (Distributed) -- the "Need for Speed" trilogy that takes a working Transformer implementation and makes it fast enough to train at scale.

---

## Table of Contents

- [Chapter 08: Device (CPU vs GPU)](#chapter-08-device-cpu-vs-gpu)
  - [Why GPUs for Deep Learning](#why-gpus-for-deep-learning)
  - [CPU vs GPU Architecture](#cpu-vs-gpu-architecture)
  - [CUDA Programming Basics](#cuda-programming-basics)
  - [GPU Memory Hierarchy](#gpu-memory-hierarchy)
  - [Parallelism Models: SIMD, SIMT, Warps](#parallelism-models-simd-simt-warps)
  - [Memory-Bound vs Compute-Bound Operations](#memory-bound-vs-compute-bound-operations)
  - [Tensor Cores](#tensor-cores)
  - [Karpathy's llm.c Project](#karpathys-llmc-project)
- [Chapter 09: Precision](#chapter-09-precision)
  - [Floating-Point Number Representations](#floating-point-number-representations)
  - [Why Reduced Precision Works](#why-reduced-precision-works)
  - [Mixed Precision Training](#mixed-precision-training)
  - [Loss Scaling](#loss-scaling)
  - [PyTorch AMP](#pytorch-amp)
  - [FP8 Training](#fp8-training)
- [Chapter 10: Distributed Training](#chapter-10-distributed-training)
  - [Why Distribute Training](#why-distribute-training)
  - [Communication Primitives](#communication-primitives)
  - [Data Parallelism and DDP](#data-parallelism-and-ddp)
  - [ZeRO Stages 1/2/3](#zero-stages-123)
  - [FSDP (Fully Sharded Data Parallel)](#fsdp-fully-sharded-data-parallel)
  - [Model Parallelism (Tensor Parallelism)](#model-parallelism-tensor-parallelism)
  - [Pipeline Parallelism](#pipeline-parallelism)
  - [Combining Parallelism Strategies (3D Parallelism)](#combining-parallelism-strategies-3d-parallelism)
- [Practical: Hardware and Cost](#practical-hardware-and-cost)
  - [GPU Comparison Table](#gpu-comparison-table)
  - [Consumer Hardware Recommendations](#consumer-hardware-recommendations)
  - [Cloud GPU Options and Pricing](#cloud-gpu-options-and-pricing)
  - [Training Cost Estimates](#training-cost-estimates)
- [Key Resources](#key-resources)

---

## Chapter 08: Device (CPU vs GPU)

### Why GPUs for Deep Learning

Deep learning is dominated by matrix multiplications and element-wise operations on large tensors. These operations are embarrassingly parallel -- the same operation is applied independently to thousands or millions of elements. CPUs, designed for low-latency sequential execution with complex control flow, are fundamentally the wrong tool for this workload. GPUs, designed for high-throughput parallel execution of simple operations, are a natural fit.

A modern CPU has 8-64 cores optimized for single-thread performance. A modern GPU has thousands of simpler cores optimized for aggregate throughput. The A100 GPU delivers 19.5 TFLOPS of FP32 compute; a high-end CPU might deliver 1-2 TFLOPS.

### CPU vs GPU Architecture

**CPU design philosophy:**
- Few cores (8-128), each very powerful
- Large caches per core (L1: 32-64 KB, L2: 256 KB-1 MB, L3: shared, 16-64 MB)
- Complex control logic: branch prediction, out-of-order execution, speculative execution
- Optimized for latency -- getting a single task done as fast as possible
- Good at complex, branching, sequential code

**GPU design philosophy:**
- Many cores (thousands), each relatively simple
- Organized into Streaming Multiprocessors (SMs): an A100 has 108 SMs, each with 64 FP32 CUDA cores
- Small caches per SM, large aggregate bandwidth
- Simple control logic: in-order execution, relies on massive parallelism to hide latency
- Optimized for throughput -- getting many simple tasks done simultaneously
- Good at uniform, parallel, data-intensive computation

The key insight: GPUs trade single-thread performance for massive parallelism. A single GPU thread is much slower than a CPU thread, but a GPU can run hundreds of thousands of threads concurrently.

### CUDA Programming Basics

CUDA (Compute Unified Device Architecture) is NVIDIA's parallel computing platform. The programming model:

1. **Host (CPU) and Device (GPU):** Code runs on the CPU and launches "kernels" on the GPU
2. **Kernels:** Functions that execute on the GPU across many threads simultaneously
3. **Thread hierarchy:**
   - **Thread:** Smallest unit of execution
   - **Warp:** 32 threads that execute in lockstep (the actual scheduling unit)
   - **Block (Thread Block):** A group of threads (up to 1024) that can share memory and synchronize
   - **Grid:** A collection of blocks that execute a kernel

```
Grid
 +-- Block (0,0)          Block (1,0)          Block (2,0)
      +-- Warp 0            +-- Warp 0           +-- Warp 0
      |    Thread 0-31      |    Thread 0-31      |    Thread 0-31
      +-- Warp 1            +-- Warp 1           +-- Warp 1
      |    Thread 32-63     |    Thread 32-63     |    Thread 32-63
      ...                   ...                  ...
```

4. **Memory management:** Data must be explicitly transferred between CPU and GPU memory (`cudaMalloc`, `cudaMemcpy`) or allocated in unified memory
5. **Synchronization:** Threads within a block can synchronize (`__syncthreads()`); across blocks requires kernel completion

A minimal CUDA kernel example (vector addition):
```c
__global__ void add(float* a, float* b, float* c, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) c[i] = a[i] + b[i];
}
// Launch: add<<<numBlocks, threadsPerBlock>>>(a, b, c, n);
```

### GPU Memory Hierarchy

Understanding the memory hierarchy is critical for writing fast GPU code. From fastest to slowest:

| Memory Type | Scope | Capacity (per SM) | Latency (cycles) | Bandwidth |
|---|---|---|---|---|
| **Registers** | Per thread | 256 KB | ~1 | ~8 TB/s |
| **Shared Memory / L1 Cache** | Per block / SM | 128-256 KB | ~20-30 | ~15-20 TB/s |
| **L2 Cache** | Global (all SMs) | 6-50 MB total | ~150-200 | ~3-5 TB/s |
| **Global Memory (HBM)** | Global | 40-80 GB total | ~400-600 | 1.5-3.35 TB/s |

Key points for deep learning:
- **Registers** are the fastest but limited; the compiler assigns them automatically
- **Shared memory** is programmer-managed SRAM on each SM. It is critical for tiling strategies in matrix multiplication -- load a tile of data from slow global memory into shared memory, then reuse it many times
- **L2 cache** is shared across all SMs. The H100 has 50 MB of L2, large enough to cache significant working sets
- **Global memory (HBM)** is where model weights, activations, and gradients live. The A100 has 80 GB of HBM2e at 2 TB/s; the H100 has 80 GB of HBM3 at 3.35 TB/s

The key optimization principle: minimize data movement between slow and fast memory. Every byte loaded from HBM that can be reused from shared memory or registers is a win.

### Parallelism Models: SIMD, SIMT, Warps

**SIMD (Single Instruction, Multiple Data):**
CPU vector instructions (SSE, AVX-512) apply one instruction to multiple data elements in a single register. For example, AVX-512 processes 16 floats simultaneously. This is "data-level parallelism within a single core."

**SIMT (Single Instruction, Multiple Threads):**
NVIDIA GPUs use SIMT, which is similar to SIMD but more flexible. All 32 threads in a warp execute the same instruction at the same time. However, unlike strict SIMD, threads can diverge (take different branches) -- though at a performance cost because divergent paths are serialized.

**Warps:**
- The warp (32 threads) is the fundamental scheduling unit on NVIDIA GPUs
- The SM's warp scheduler selects warps that are ready to execute and issues instructions
- When a warp is waiting on memory (which takes hundreds of cycles), the scheduler switches to another ready warp -- this is how GPUs hide memory latency
- An SM can have many resident warps (e.g., 64 on an A100), so there is always work to do while waiting on memory
- **Warp divergence:** If threads in a warp take different branches of an `if` statement, both paths are executed serially and threads not on the active path are masked. This wastes cycles. Writing GPU code that avoids warp divergence is important for performance.

**Occupancy:**
The ratio of active warps to the maximum possible warps on an SM. Higher occupancy generally means better latency hiding, though it is not always the determining factor for performance.

### Memory-Bound vs Compute-Bound Operations

This distinction is fundamental to GPU performance optimization, explained brilliantly in Horace He's "Making Deep Learning Go Brrrr From First Principles."

**Arithmetic Intensity** = FLOPs performed / Bytes transferred

Compare this to the GPU's **compute-to-bandwidth ratio:**
- A100: 19.5 TFLOPS / 2 TB/s = ~10 FLOPs/byte
- H100: 990 TFLOPS (FP16 Tensor) / 3.35 TB/s = ~295 FLOPs/byte

**Memory-bound operations** have low arithmetic intensity. The GPU spends most of its time waiting for data to arrive from memory, not computing. Examples:
- Element-wise operations (ReLU, adding bias, dropout)
- Reductions (layer norm, softmax)
- These do O(1) or O(n) FLOPs per element loaded

**Compute-bound operations** have high arithmetic intensity. The GPU's ALUs are the bottleneck. Examples:
- Matrix multiplication (matmul): O(n) FLOPs per element loaded (for large matrices)
- Convolutions

**Implications for optimization:**
- For memory-bound ops: **kernel fusion** is the key optimization. Fuse multiple element-wise operations into a single kernel so data is loaded from HBM once and multiple operations are applied in registers/shared memory before writing back. This is exactly what PyTorch's `torch.compile` and Triton aim to do.
- For compute-bound ops: use hardware-optimized libraries (cuBLAS, cuDNN) and Tensor Cores. Ensure matrices are the right sizes and alignments.
- In practice, most of a Transformer's compute time is in the matmuls (compute-bound), but the many small element-wise operations (memory-bound) can add up significantly if not fused.

### Tensor Cores

Tensor Cores are specialized hardware units on NVIDIA GPUs (Volta and later) designed to accelerate matrix multiply-accumulate operations.

- **Operation:** D = A x B + C, where A, B, C, D are small matrices (e.g., 4x4 or 16x16)
- **Throughput:** A single Tensor Core on the H100 can perform 1,024 FP operations per clock cycle
- **Data types supported:**
  - V100: FP16 inputs, FP32 accumulation
  - A100: FP16, BF16, TF32, FP64, INT8, INT4
  - H100: All of the above plus FP8 (E4M3, E5M2)
  - B200: All of the above plus FP4

Tensor Cores deliver an order-of-magnitude more throughput than regular CUDA cores for matrix operations. The A100 does 19.5 TFLOPS with CUDA cores (FP32) but 312 TFLOPS with Tensor Cores (FP16). This is why precision (Chapter 09) matters so much -- using lower precision unlocks Tensor Core performance.

### Karpathy's llm.c Project

[llm.c](https://github.com/karpathy/llm.c) is Andrej Karpathy's project to implement LLM training in pure C and CUDA, with no dependency on PyTorch, Python, or any ML framework. It is the definitive hands-on resource for understanding Chapters 08-10.

**What it demonstrates:**
- GPT-2 training in ~5,000 lines of C/CUDA
- Every kernel is written explicitly: matmul, attention, layernorm, softmax, GELU, embedding, cross-entropy loss
- Progressive optimization: from naive CPU C code to optimized CUDA with cuBLAS, cuDNN Flash Attention, kernel fusion, and bf16 mixed precision
- Multi-GPU training with NCCL

**Key files:**
- `train_gpt2.c` -- CPU-only C implementation (the starting point)
- `train_gpt2_fp32.cu` -- FP32 CUDA implementation
- `train_gpt2.cu` -- Fully optimized: mixed precision (bf16), flash attention, multi-GPU, CUDA graphs
- `dev/cuda/` -- A library of kernel implementations at various optimization levels, extensively documented. This is a goldmine for learning CUDA kernel development.

**Performance milestones:**
- Matches, then exceeds PyTorch nightly performance (by ~7%)
- GPT-2 (124M): ~90 minutes on 8xA100, cost ~$20
- GPT-2 (1.6B): ~24 hours on 8xH100, cost ~$672
- Achieves ~60% model FLOPs utilization (MFU), which is excellent

**Key optimization techniques visible in llm.c:**
- cuBLASLt for matmuls with fused bias and GELU activation
- cuDNN Flash Attention
- Custom fused softmax kernels with optimized block sizes
- Fused classifier kernel that combines the last layer forward pass, loss computation, and backward pass kickoff
- CUDA graphs to reduce kernel launch overhead
- Overlapping computation and communication for multi-GPU

**Why it matters for LLM101n:**
llm.c is essentially the practical lab companion for Chapters 08-10. It shows you exactly what happens when you move from Python/PyTorch to raw C/CUDA, what each optimization buys you, and how a real training loop works at the metal.

---

## Chapter 09: Precision

### Floating-Point Number Representations

All floating-point formats follow the same structure: `(-1)^sign x 2^(exponent - bias) x (1 + mantissa)`.

| Format | Total Bits | Sign | Exponent | Mantissa | Dynamic Range | Decimal Precision |
|---|---|---|---|---|---|---|
| **FP32** (float) | 32 | 1 | 8 | 23 | ~1e-38 to ~3e38 | ~7 digits |
| **TF32** | 19 | 1 | 8 | 10 | Same as FP32 | ~3 digits |
| **FP16** (half) | 16 | 1 | 5 | 10 | ~6e-8 to 65504 | ~3 digits |
| **BF16** (bfloat16) | 16 | 1 | 8 | 7 | Same as FP32 | ~2 digits |
| **FP8 E4M3** | 8 | 1 | 4 | 3 | ~0.001 to 448 | ~1 digit |
| **FP8 E5M2** | 8 | 1 | 5 | 2 | ~6e-8 to 57344 | <1 digit |

**Key distinctions:**
- **FP16** has more mantissa bits (precision) but much less dynamic range than BF16. The maximum representable value is 65504, which can cause overflows during training.
- **BF16** has the same dynamic range as FP32 (8 exponent bits) but less precision (7 mantissa bits vs 23). This makes it a drop-in replacement for FP32 in most training scenarios without needing loss scaling.
- **TF32** is NVIDIA's format (A100+) that uses FP32 range with reduced mantissa (10 bits). It is used automatically by Tensor Cores when FP32 matmuls are requested on A100+. You get most of the speed benefit without code changes.
- **FP8 E4M3** trades dynamic range for precision -- used for forward pass (weights and activations need more precision).
- **FP8 E5M2** trades precision for dynamic range -- used for backward pass (gradients need more range).

### Why Reduced Precision Works

Neural networks are surprisingly tolerant of reduced numerical precision:

1. **Gradient descent is inherently noisy.** SGD with minibatches already introduces stochastic noise into gradients. The quantization noise from lower precision is often smaller than the SGD noise.

2. **Overparameterization provides redundancy.** Neural networks have far more parameters than strictly needed, providing robustness to small perturbations in any individual value.

3. **The loss landscape is smooth enough.** For large models, the loss surface is relatively smooth in the relevant directions, so small errors in gradient computation do not derail optimization.

4. **Accumulation in higher precision preserves accuracy.** The key trick: perform individual multiply operations in low precision (fast) but accumulate the results in higher precision (accurate). A matmul of FP16 inputs accumulated into FP32 output loses very little accuracy compared to full FP32.

5. **The master copy of weights stays in FP32.** Even when forward/backward passes use FP16/BF16, the optimizer maintains a full-precision copy of the weights. Small gradient updates that would be rounded to zero in FP16 are captured in the FP32 master weights.

### Mixed Precision Training

Mixed precision training, introduced in the paper "Mixed Precision Training" (Micikevicius et al., 2018, ICLR 2018), uses a combination of FP32 and FP16 (or BF16) to train models faster with less memory while maintaining FP32-level accuracy.

**The recipe (FP16 mixed precision):**
1. Maintain a **master copy of weights in FP32**
2. For each training step:
   a. Cast weights to FP16
   b. Run forward pass in FP16 (half the memory for activations)
   c. Compute loss in FP32
   d. Scale the loss (see Loss Scaling below)
   e. Run backward pass in FP16 (half the memory for gradients)
   f. Unscale gradients back to FP32
   g. Update the FP32 master weights with the optimizer

**Memory savings:**
- Activations: 2x smaller (FP16 vs FP32)
- Gradients: 2x smaller
- Weights: stored in both FP32 (master) and FP16 (working copy), so 1.5x total vs pure FP32
- Net: typically 1.5-2x memory reduction, enabling larger batch sizes or models

**Speed improvement:**
- FP16 Tensor Core operations are 2-8x faster than FP32 CUDA core operations
- Less memory bandwidth consumed, helping memory-bound operations
- Typical end-to-end speedup: 1.5-3x

**BF16 mixed precision (the simpler variant):**
- Same idea but using BF16 instead of FP16
- Because BF16 has the same dynamic range as FP32, loss scaling is generally not needed
- BF16 is available on A100+ (NVIDIA), TPUs (Google), and recent AMD GPUs
- This is what llm.c uses, and it is the standard for modern LLM training

### Loss Scaling

Loss scaling solves a specific problem with FP16 training: many gradient values are very small and fall into the "subnormal" range or round to zero in FP16 (the minimum positive normal FP16 value is ~6e-5).

**How it works:**
1. Before the backward pass, multiply the loss by a large scaling factor (e.g., 1024 or 65536)
2. This shifts all gradient values up by the same factor, moving small gradients into FP16's representable range
3. After the backward pass, divide all gradients by the same scaling factor to restore correct values
4. If the scaling factor causes overflow (inf/NaN in gradients), skip the weight update and reduce the scaling factor
5. If updates succeed consistently, gradually increase the scaling factor

**Dynamic loss scaling** (used by PyTorch AMP):
- Starts with a large scale factor (e.g., 65536)
- Monitors for inf/NaN in gradients after each step
- If overflow detected: skip step, halve the scale factor
- If N consecutive steps succeed (e.g., 2000): double the scale factor
- This automatically finds the right balance

**With BF16, loss scaling is usually unnecessary** because BF16's 8 exponent bits provide the same dynamic range as FP32. This is a major practical advantage of BF16 over FP16.

### PyTorch AMP

PyTorch's Automatic Mixed Precision (AMP) is in `torch.amp` (formerly `torch.cuda.amp`). It provides two key components:

**`torch.autocast`:** A context manager that automatically selects the precision for each operation:
```python
with torch.autocast(device_type="cuda", dtype=torch.float16):
    output = model(input)
    loss = loss_fn(output, target)
```

Operations are categorized:
- **Always FP16/BF16:** matmul, conv2d, linear (these benefit most from Tensor Cores)
- **Always FP32:** loss functions, softmax, layer norm, batch norm (these need precision)
- **Promoted:** operations that need matching dtypes get promoted to the wider type

**`torch.amp.GradScaler`:** Implements dynamic loss scaling for FP16 training:
```python
scaler = torch.amp.GradScaler()

for input, target in data:
    optimizer.zero_grad()
    with torch.autocast(device_type="cuda", dtype=torch.float16):
        output = model(input)
        loss = loss_fn(output, target)

    scaler.scale(loss).backward()    # Scale loss before backward
    scaler.step(optimizer)           # Unscale gradients, then step (or skip if overflow)
    scaler.update()                  # Adjust scale factor
```

**For BF16, the pattern is simpler** (no scaler needed):
```python
with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
    output = model(input)
    loss = loss_fn(output, target)

loss.backward()
optimizer.step()
```

### FP8 Training

FP8 training is the frontier of reduced precision, available on NVIDIA Hopper (H100) and Blackwell (B200) GPUs.

**Two FP8 formats:**
- **E4M3** (4 exponent, 3 mantissa): Higher precision, lower range. Used for forward pass weights and activations.
- **E5M2** (5 exponent, 2 mantissa): Lower precision, higher range. Used for backward pass gradients.

**NVIDIA Transformer Engine:**
FP8 training is complex enough that NVIDIA provides a dedicated library, [Transformer Engine](https://github.com/NVIDIA/TransformerEngine), which:
- Automatically determines which operations can use FP8
- Manages per-tensor scaling factors (calibrated dynamically)
- Handles the E4M3/E5M2 split between forward and backward passes
- Provides drop-in replacements for standard Transformer layers

**MXFP8 (Blackwell and later):**
Block-scaled FP8 where each block of 32 values has its own scaling factor, enabling better utilization of the E4M3 format across both forward and backward passes.

**Performance:** FP8 provides roughly 2x the Tensor Core throughput of FP16/BF16. The H100 delivers 1,979 TFLOPS for FP8 vs 990 TFLOPS for FP16.

---

## Chapter 10: Distributed Training

### Why Distribute Training

Two driving forces:

1. **Speed:** Training a large model on a single GPU takes too long. GPT-2 (124M) takes ~90 minutes on 8 GPUs; on a single GPU it would take ~12 hours. GPT-3 (175B) would take years on a single GPU.

2. **Memory:** Large models do not fit on a single GPU. A 7B parameter model in FP32 requires 28 GB just for the weights; with gradients, optimizer states (AdamW stores 2 additional copies), and activations, the total can be 10-20x the weight size. A 70B model needs hundreds of GB.

### Communication Primitives

Distributed training requires GPUs to exchange data. The key collective operations (implemented by NCCL -- NVIDIA Collective Communications Library):

**AllReduce:** Every GPU contributes a tensor; every GPU receives the element-wise sum (or other reduction). Used in DDP to synchronize gradients.
```
GPU 0: [1, 2, 3]  --\                   /--> [10, 20, 30]
GPU 1: [4, 5, 6]  ---+--> AllReduce -->-+--> [10, 20, 30]
GPU 2: [5, 13, 21] --/                  \--> [10, 20, 30]
```

**ReduceScatter:** Reduce (sum) across GPUs, then scatter the result so each GPU gets a different chunk. Used in ZeRO/FSDP for gradient synchronization.
```
GPU 0: [1, 2, 3]  --\                        /--> [10]      (chunk 0)
GPU 1: [4, 5, 6]  ---+--> ReduceScatter -->-+--> [20]      (chunk 1)
GPU 2: [5, 13, 21] --/                      \--> [30]      (chunk 2)
```

**AllGather:** Each GPU contributes a chunk; every GPU receives all chunks concatenated. Used in ZeRO/FSDP to reconstruct full parameters before forward/backward.
```
GPU 0: [A]  --\                    /--> [A, B, C]
GPU 1: [B]  ---+--> AllGather -->-+--> [A, B, C]
GPU 2: [C]  --/                   \--> [A, B, C]
```

**Broadcast:** One GPU sends data to all others.

**Bandwidth and latency:** Communication speed depends on the interconnect:
- **NVLink (intra-node):** 600-900 GB/s bidirectional (H100 NVLink 4.0: 900 GB/s)
- **PCIe Gen 5:** ~64 GB/s
- **InfiniBand (inter-node):** 200-400 Gb/s (~25-50 GB/s)

NVLink within a node is fast enough that multi-GPU training on a single 8-GPU node has minimal communication overhead. Inter-node communication is the bottleneck for large-scale training.

### Data Parallelism and DDP

**Basic Data Parallelism:**
1. Replicate the entire model on each GPU
2. Split each minibatch across GPUs (each GPU gets a micro-batch)
3. Each GPU computes forward/backward independently on its micro-batch
4. Average gradients across all GPUs (AllReduce)
5. Each GPU updates its local copy of the model (identically)

All GPUs maintain identical model weights at all times.

**PyTorch DistributedDataParallel (DDP):**
```python
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP

dist.init_process_group("nccl")
model = DDP(model.to(rank), device_ids=[rank])

# Training loop is identical to single-GPU
for input, target in dataloader:
    output = model(input)
    loss = loss_fn(output, target)
    loss.backward()     # Gradient AllReduce happens here, overlapped with backward
    optimizer.step()
```

**Key DDP optimizations:**
- **Gradient bucketing:** Gradients are grouped into buckets (~25 MB each) and AllReduced bucket-by-bucket as they become ready during the backward pass. This overlaps communication with computation.
- **No data broadcast needed after init:** Because all GPUs start with the same weights and apply the same averaged gradients, they stay in sync.

**Launching DDP:**
```bash
torchrun --nproc_per_node=8 --nnodes=2 --node_rank=0 \
    --master_addr="node0" --master_port=29500 train.py
```

**Limitations of DDP:**
- Every GPU holds a full copy of model weights, gradients, and optimizer states
- For a 7B model with AdamW in FP32: 28 GB (weights) + 28 GB (gradients) + 56 GB (optimizer: momentum + variance) = 112 GB per GPU -- exceeds the 80 GB of an A100
- DDP does not help with models that are too large for a single GPU's memory

### ZeRO Stages 1/2/3

ZeRO (Zero Redundancy Optimizer), from the paper "ZeRO: Memory Optimizations Toward Training Trillion Parameter Models" (Rajbhandari et al., 2020), addresses DDP's redundancy problem. With N GPUs in DDP, the full model state is replicated N times. ZeRO partitions (shards) these states across GPUs.

For a model with parameter count P, using mixed precision + AdamW, the per-GPU memory for model states in DDP is:
- Weights (FP16): 2P bytes
- Gradients (FP16): 2P bytes
- Optimizer states (FP32 master weights + momentum + variance): 4P + 4P + 4P = 12P bytes
- **Total: 16P bytes per GPU (all redundant across N GPUs)**

**ZeRO Stage 1: Partition Optimizer States**
- Each GPU stores only 1/N of the optimizer states
- Weights and gradients are still fully replicated
- Per-GPU memory: 2P + 2P + 12P/N = 4P + 12P/N bytes
- With 8 GPUs: 4P + 1.5P = 5.5P bytes (vs 16P for DDP -- a 2.9x reduction)
- Communication: same as DDP (AllReduce on gradients), no extra cost

**ZeRO Stage 2: Partition Gradients + Optimizer States**
- Each GPU stores only 1/N of gradients and optimizer states
- Weights are still fully replicated
- Per-GPU memory: 2P + (2P + 12P)/N = 2P + 14P/N bytes
- With 8 GPUs: 2P + 1.75P = 3.75P bytes (4.3x reduction)
- Communication: uses ReduceScatter instead of AllReduce for gradients (same total volume)

**ZeRO Stage 3: Partition Everything (Weights + Gradients + Optimizer States)**
- Each GPU stores only 1/N of all model states
- Per-GPU memory: 16P/N bytes
- With 8 GPUs: 2P bytes (8x reduction)
- Communication: requires AllGather to reconstruct parameters before each forward/backward operation, then discards them. Adds ~1.5x the communication volume of DDP.
- Enables training models N times larger than what fits on a single GPU

**Trade-offs:**
| Stage | Memory Reduction | Extra Communication | Complexity |
|---|---|---|---|
| Stage 1 | ~3x | None | Low |
| Stage 2 | ~4-5x | None (same volume, different pattern) | Low |
| Stage 3 | ~Nx | ~1.5x more volume | Medium |

### FSDP (Fully Sharded Data Parallel)

FSDP is PyTorch's native implementation of ZeRO Stage 3 concepts, originally developed by Facebook AI Research (FairScale) and upstreamed into PyTorch core (v1.11+). PyTorch 2.x includes FSDP2.

**How FSDP works:**
1. Model parameters are sharded across GPUs -- each GPU holds only its 1/N portion
2. Before a layer's forward pass: AllGather to reconstruct the full parameters on all GPUs
3. Run forward computation
4. Discard the non-local parameters (free memory)
5. Before backward: AllGather again to reconstruct parameters
6. Run backward computation
7. ReduceScatter gradients so each GPU has gradients for its shard
8. Each GPU updates its shard of the optimizer states

```python
from torch.distributed.fsdp import FullyShardedDataParallel as FSDP

model = FSDP(
    model,
    sharding_strategy=ShardingStrategy.FULL_SHARD,  # ZeRO-3 equivalent
    mixed_precision=MixedPrecision(
        param_dtype=torch.bfloat16,
        reduce_dtype=torch.bfloat16,
    ),
)
```

**FSDP sharding strategies:**
- `FULL_SHARD`: ZeRO Stage 3 (partition everything)
- `SHARD_GRAD_OP`: ZeRO Stage 2 (partition gradients + optimizer states)
- `NO_SHARD`: Equivalent to DDP

**FSDP vs DeepSpeed ZeRO:**
- FSDP: Native PyTorch, simpler API, easier debugging, community support
- DeepSpeed: More features (ZeRO-Infinity with NVMe offloading, ZeRO++, advanced profiling), better documentation for very large models, JSON config-based
- Both implement the same core ideas; the choice is often pragmatic (ecosystem, team familiarity)

### Model Parallelism (Tensor Parallelism)

When a single layer is too large or too slow on one GPU, split the layer's tensors across GPUs.

**Tensor Parallelism (TP):**
Split individual weight matrices across GPUs. For a linear layer `Y = XW`:
- Split W column-wise across GPUs: `W = [W1 | W2]`
- Each GPU computes `Y_i = X * W_i` independently
- Combine results with AllReduce or AllGather

**For Transformers (Megatron-LM style):**
- Attention heads are naturally parallelizable: split heads across GPUs
- MLP layers: split the first linear layer column-wise, split the second row-wise
- Requires only two AllReduce operations per Transformer layer (one in attention, one in MLP)

**Characteristics:**
- Requires very fast interconnect (NVLink) because communication happens within each layer
- Best suited for intra-node parallelism (8 GPUs on one node)
- Reduces per-GPU memory proportionally
- Reduces per-GPU computation proportionally

### Pipeline Parallelism

Split the model by layers across GPUs. GPU 0 gets layers 0-11, GPU 1 gets layers 12-23, etc.

**Naive pipeline parallelism** has a "bubble" problem: while GPU 0 processes the forward pass, GPU 1 is idle; while GPU 1 processes backward, GPU 0 is idle.

**GPipe (Google, 2019):**
- Split each minibatch into micro-batches
- Pipeline micro-batches through stages
- Reduces bubble overhead from O(1) to O(M) where M is the number of micro-batches
- Bubble fraction = (P-1) / (P-1+M) where P = pipeline stages

**Interleaved scheduling (Megatron-LM):**
- Assign non-contiguous layers to each GPU (e.g., GPU 0 gets layers 0-3 and 12-15)
- Reduces pipeline bubble further by enabling more interleaving

**Characteristics:**
- Lower communication requirements than tensor parallelism (only activation tensors at boundaries)
- Suitable for inter-node parallelism (slower interconnects)
- Pipeline bubbles reduce efficiency (typically 70-90% efficiency depending on schedule)

### Combining Parallelism Strategies (3D Parallelism)

State-of-the-art LLM training uses all three forms of parallelism simultaneously:

```
               Data Parallel (DP)
              /                  \
   [Node 0: 8 GPUs]     [Node 1: 8 GPUs]     ... more DP replicas
    |                     |
    TP within node        TP within node
    (split layers         (split layers
     across GPUs)          across GPUs)
    |                     |
    PP across groups      PP across groups
    (split model          (split model
     into stages)          into stages)
```

**Typical configuration for large models (e.g., 70B+ on 8-GPU nodes):**
- **Tensor Parallelism = 8** (within a node, over NVLink)
- **Pipeline Parallelism = 4-8** (across nodes, over InfiniBand)
- **Data Parallelism = total_GPUs / (TP x PP)** (across remaining GPUs, with ZeRO Stage 1)

**Example: Training a 175B model on 512 GPUs (64 nodes of 8):**
- TP = 8 (within each node)
- PP = 8 (across 8 nodes per pipeline)
- DP = 512 / (8 x 8) = 8 data-parallel replicas
- Each DP replica spans 8 nodes (64 GPUs)

---

## Practical: Hardware and Cost

### GPU Comparison Table

| GPU | VRAM | HBM Bandwidth | FP16 Tensor TFLOPS | FP8 Tensor TFLOPS | Interconnect | Year |
|---|---|---|---|---|---|---|
| **RTX 4090** | 24 GB GDDR6X | 1.0 TB/s | 165 | -- | PCIe 4.0 | 2022 |
| **RTX 5090** | 32 GB GDDR7 | 1.8 TB/s | ~330 | ~660 | PCIe 5.0 | 2025 |
| **A100 SXM** | 80 GB HBM2e | 2.0 TB/s | 312 | -- | NVLink 3.0 (600 GB/s) | 2020 |
| **H100 SXM** | 80 GB HBM3 | 3.35 TB/s | 990 | 1,979 | NVLink 4.0 (900 GB/s) | 2023 |
| **H200** | 141 GB HBM3e | 4.8 TB/s | 990 | 1,979 | NVLink 4.0 | 2024 |
| **B200** | 180 GB HBM3e | 8.0 TB/s | ~2,000 | ~4,500 | NVLink 5.0 | 2025 |

### Consumer Hardware Recommendations

**For learning and small-scale experiments (Chapters 08-09):**
- **RTX 4060 Ti 16GB** (~$400-450): Good entry point, can train GPT-2 (124M), fine-tune 7B models with quantization
- **RTX 4070 Ti Super 16GB** (~$750-800): Better compute, same memory class

**For serious local training:**
- **RTX 4090 24GB** (~$1,600-2,000): The best consumer GPU for ML. 24 GB VRAM handles training models up to ~1B parameters from scratch and fine-tuning up to ~20-30B with LoRA/QLoRA
- **RTX 5090 32GB** (~$2,000): Blackwell architecture with 32 GB GDDR7, FP8 support, ~2x the 4090's performance. Best consumer option as of early 2025.

**Key considerations:**
- VRAM is the most important spec for ML; you cannot train what you cannot fit in memory
- Consumer GPUs lack NVLink, making multi-GPU setups less effective (PCIe only)
- Consumer GPUs lack ECC memory (occasional bit flips during very long training runs)
- Power draw is significant: RTX 5090 draws 575W, requiring a 1000W PSU

### Cloud GPU Options and Pricing

Prices as of early 2025 (on-demand, approximate, per GPU hour):

| Provider | A100 80GB | H100 80GB | Notes |
|---|---|---|---|
| **Lambda Labs** | $1.29/hr | $2.49/hr | Simple pricing, good docs |
| **RunPod** | $0.75-1.64/hr | $1.90-3.29/hr | Community cloud + secure cloud tiers |
| **Vast.ai** | $0.50-1.50/hr | $2.00-4.00/hr | Marketplace with variable pricing |
| **AWS (p4d/p5)** | ~$4.09/hr | ~$3.90/hr | On-demand; reserved/spot much cheaper |
| **Azure** | ~$3.40/hr | ~$6.98/hr | On-demand pricing |
| **GCP** | ~$3.67/hr | ~$3.40/hr | On-demand; preemptible cheaper |
| **CoreWeave** | ~$2.06/hr | ~$2.23/hr | Kubernetes-native, GPU-focused |

**Tips:**
- **Spot/preemptible instances** can be 60-70% cheaper but may be interrupted. Good for training with checkpointing.
- **Smaller providers** (Lambda, RunPod, Vast.ai) are significantly cheaper than hyperscalers for pure GPU compute.
- **Multi-GPU nodes** are essential for distributed training (Chapter 10). An 8xA100 or 8xH100 node with NVLink is the standard unit.
- Lambda Labs 8xA100 node: ~$10/hr; 8xH100 node: ~$20/hr

### Training Cost Estimates

Rough cost estimates using cloud GPUs (as of 2025):

| Model | Parameters | Hardware | Time | Approx. Cost |
|---|---|---|---|---|
| GPT-2 (124M) | 124M | 1x A100 | ~12 hours | ~$15-25 |
| GPT-2 (124M) | 124M | 8x A100 node | ~90 min | ~$15-20 |
| GPT-2 (1.6B) | 1.6B | 8x H100 node | ~24 hours | ~$500-700 |
| GPT-3 scale (175B) | 175B | 1024x A100 | ~34 days | ~$1-5M |
| LLaMA-2 (7B) | 7B | 8x A100 node | ~10 days | ~$2,000-5,000 |
| LLaMA-2 (70B) | 70B | 64x A100 (8 nodes) | ~25 days | ~$100,000-200,000 |

**For LLM101n course work specifically:**
- Chapters 08-09 exercises: GPT-2 (124M) training. Budget $20-50 with spot instances.
- Chapter 10 exercises: Multi-GPU GPT-2. Budget $50-100 for a few hours on an 8xA100 node.
- Reproducing GPT-2 (124M) end-to-end in llm.c: ~$20 on 8xA100 per the Karpathy benchmark.

---

## Key Resources

### Primary Resources (Karpathy)

| Resource | URL | Description |
|---|---|---|
| LLM101n Course Outline | https://github.com/karpathy/LLM101n | Official course syllabus with chapter descriptions |
| llm.c Repository | https://github.com/karpathy/llm.c | LLM training in pure C/CUDA. The definitive resource for Chapters 08-10. |
| llm.c dev/cuda kernels | https://github.com/karpathy/llm.c/blob/master/dev/cuda/README.md | Documented CUDA kernel library with progressive optimization levels |
| "Let's reproduce GPT-2 (124M)" video | https://www.youtube.com/watch?v=l8pRSuU81PU | 4-hour video building and training GPT-2 from scratch. Covers device, precision, and speed optimization. |
| build-nanogpt repo | https://github.com/karpathy/build-nanogpt | Companion code for the GPT-2 reproduction video |
| GPT-2 (124M) in 90 min for $20 | https://github.com/karpathy/llm.c/discussions/481 | Benchmarks and reproduction guide |
| GPT-2 (1.6B) in 24 hours for $672 | https://github.com/karpathy/llm.c/discussions/677 | Scaling up to the full GPT-2 model |

### GPU Architecture and CUDA

| Resource | URL | Description |
|---|---|---|
| NVIDIA CUDA Programming Guide | https://docs.nvidia.com/cuda/cuda-c-programming-guide/ | Official reference for CUDA programming model, thread hierarchy, memory model |
| NVIDIA CUDA Toolkit Docs | https://docs.nvidia.com/cuda/ | Full toolkit documentation |
| Making Deep Learning Go Brrrr (Horace He) | https://horace.io/brrr_intro.html | Essential blog post on memory-bound vs compute-bound and GPU performance from first principles |
| NVIDIA Deep Learning Performance Guide | https://docs.nvidia.com/deeplearning/performance/dl-performance-memory-limited/index.html | Official guide on memory-limited layer performance |
| GPU Architecture Tutorial (eunomia) | https://eunomia.dev/others/cuda-tutorial/04-gpu-architecture/ | Accessible explanation of GPU architecture and execution model |
| NVIDIA Hopper Architecture In-Depth | https://developer.nvidia.com/blog/nvidia-hopper-architecture-in-depth/ | Technical deep dive into H100 architecture |
| Tim Dettmers: Which GPU for Deep Learning | https://timdettmers.com/2023/01/30/which-gpu-for-deep-learning/ | Comprehensive GPU buying guide (2023, foundational analysis still relevant) |

### Precision and Mixed Precision Training

| Resource | URL | Description |
|---|---|---|
| Mixed Precision Training Paper (Micikevicius et al., 2018) | https://arxiv.org/abs/1710.03740 | The foundational paper. Published at ICLR 2018. |
| PyTorch AMP Tutorial | https://docs.pytorch.org/tutorials/recipes/recipes/amp_recipe.html | Official PyTorch Automatic Mixed Precision recipe |
| PyTorch AMP Documentation | https://docs.pytorch.org/docs/stable/amp.html | API reference for torch.amp |
| PyTorch Mixed Precision Blog Post | https://pytorch.org/blog/what-every-user-should-know-about-mixed-precision-training-in-pytorch/ | Practical guide to mixed precision in PyTorch |
| FP8 Primer (NVIDIA Transformer Engine) | https://docs.nvidia.com/deeplearning/transformer-engine/user-guide/examples/fp8_primer.html | Comprehensive introduction to FP8 training |
| NVIDIA Transformer Engine | https://github.com/NVIDIA/TransformerEngine | Library for FP8/FP4 accelerated Transformer training |
| NVIDIA FP8 Introduction Blog | https://developer.nvidia.com/blog/floating-point-8-an-introduction-to-efficient-lower-precision-ai-training/ | Accessible overview of FP8 formats and their applications |

### Distributed Training

| Resource | URL | Description |
|---|---|---|
| ZeRO Paper (Rajbhandari et al., 2020) | https://arxiv.org/abs/1910.02054 | "ZeRO: Memory Optimizations Toward Training Trillion Parameter Models" |
| DeepSpeed Documentation | https://www.deepspeed.ai/ | Microsoft's distributed training library |
| DeepSpeed ZeRO Tutorial | https://www.deepspeed.ai/tutorials/zero/ | Official ZeRO tutorial with configuration examples |
| PyTorch Distributed Overview | https://docs.pytorch.org/tutorials/beginner/dist_overview.html | Entry point for all PyTorch distributed training |
| PyTorch DDP Tutorial | https://docs.pytorch.org/tutorials/intermediate/ddp_tutorial.html | Getting started with DistributedDataParallel |
| PyTorch DDP Theory | https://docs.pytorch.org/tutorials/beginner/ddp_series_theory.html | Conceptual explanation of DDP |
| PyTorch FSDP Tutorial | https://docs.pytorch.org/tutorials/intermediate/FSDP_tutorial.html | Getting started with Fully Sharded Data Parallel |
| FSDP vs DeepSpeed (HuggingFace) | https://huggingface.co/docs/accelerate/en/concept_guides/fsdp_and_deepspeed | Practical comparison of the two frameworks |
| Megatron-LM Paper | https://arxiv.org/abs/1909.08053 | "Megatron-LM: Training Multi-Billion Parameter Language Models Using Model Parallelism" |
| Megatron-LM Repository | https://github.com/NVIDIA/Megatron-LM | NVIDIA's framework for large-scale model parallelism |
| NCCL Collective Operations | https://docs.nvidia.com/deeplearning/nccl/user-guide/docs/usage/collectives.html | Official documentation for NCCL communication primitives |
| Sumanthrh: Distributed Training Guide | https://sumanthrh.com/post/distributed-and-efficient-finetuning/ | Comprehensive overview of distributed training strategies |
| Microsoft ZeRO Blog Post | https://www.microsoft.com/en-us/research/blog/zero-deepspeed-new-system-optimizations-enable-training-models-with-over-100-billion-parameters/ | Accessible explanation of ZeRO innovations |

### Supplementary Blog Posts and Tutorials

| Resource | URL | Description |
|---|---|---|
| Line-by-Line GPT-2 Reproduction (TDS) | https://towardsdatascience.com/line-by-line-lets-reproduce-gpt-2-section-1-b26684f98492/ | Detailed walkthrough of Karpathy's GPT-2 video, Section 1 |
| Line-by-Line GPT-2 Hardware Optimization (TDS) | https://towardsdatascience.com/line-by-line-lets-reproduce-gpt-2-section-2-hardware-optimization-86e71c91d9bb/ | Section 2 focusing on hardware optimization techniques |
| Line-by-Line GPT-2 Training (TDS) | https://towardsdatascience.com/line-by-line-lets-reproduce-gpt-2-section-3-training-f2fef87880fc/ | Section 3 covering the training process |
| Colossal-AI Parallelism Concepts | https://colossalai.org/docs/concepts/paradigms_of_parallelism/ | Clear explanation of different parallelism paradigms |
| PyTorch Lightning Model Parallel | https://lightning.ai/docs/pytorch/stable/advanced/model_parallel.html | Practical guide to model parallelism with Lightning |
| NVIDIA GPU Comparison (BIZON) | https://bizon-tech.com/blog/nvidia-b200-b100-h200-h100-a100-comparison | Detailed comparison of data center GPUs |
| Cloud GPU Pricing (Lambda) | https://lambda.ai/pricing | Current cloud GPU pricing |
| Cloud GPU Pricing (RunPod) | https://www.runpod.io/pricing | Current cloud GPU pricing |

---

## Suggested Study Path

1. **Start with Horace He's blog post** -- "Making Deep Learning Go Brrrr From First Principles" gives you the mental model for everything in Chapters 08-10.

2. **Watch Karpathy's "Let's reproduce GPT-2 (124M)"** -- The 4-hour video covers moving from pure Python to optimized CUDA, mixed precision, and multi-GPU training.

3. **Read through llm.c** -- Start with `train_gpt2.c` (CPU, pure C), then `train_gpt2_fp32.cu` (CUDA), then `train_gpt2.cu` (fully optimized with bf16 + multi-GPU). The `dev/cuda/` directory is a self-contained CUDA kernel tutorial.

4. **Read the Mixed Precision Training paper** (Micikevicius et al., 2018) -- Short, clear, foundational.

5. **Try PyTorch AMP** on a small model. Compare FP32, FP16+GradScaler, and BF16 training in terms of speed, memory, and loss curves.

6. **Read the ZeRO paper** -- Understand the memory analysis and the three stages.

7. **Try PyTorch DDP and FSDP** -- Start with DDP on 2+ GPUs (cloud), then try FSDP to see the memory savings.

8. **Reproduce GPT-2 (124M) in llm.c** -- The ultimate hands-on exercise: $20, 90 minutes, and you understand everything from silicon to convergence.
