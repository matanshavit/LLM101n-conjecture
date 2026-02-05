# LLM101n Curriculum: Let's Build a Storyteller

A structured learning path through all 17 chapters of Karpathy's LLM101n course, using publicly available materials. The end goal is a **Storyteller AI** — a web app that creates, refines, and illustrates short stories.

## How to Use This Curriculum

Each chapter has:
- **Objectives** — what you should understand after completing it
- **Do** — the hands-on work (videos to code along with, code to write, papers to read)
- **Checkpoint** — how to verify you've learned the material before moving on
- **Supplementary** — optional deeper resources for topics with weaker Karpathy coverage

Chapters are ordered by dependency, not by syllabus number. Some are grouped where topics naturally overlap.

---

## Prerequisites

Before starting, ensure you have:
- Python 3.x installed
- PyTorch installed (`pip install torch`) — [install guide](https://pytorch.org/get-started/locally/)
- Jupyter Notebook or VS Code
- A computer with a CPU (no GPU needed until Chapter 08)
- Basic comfort with Python (variables, loops, functions, lists, dicts)

If you need a math refresher:
- **Probability basics** — Khan Academy or any intro stats resource
- **Linear algebra intuition** — [3Blue1Brown: Essence of Linear Algebra](https://www.3blue1brown.com/topics/linear-algebra), videos 1-4
- **Calculus** — understanding of derivatives and chain rule (covered in Ch02)

---

## Part I: Foundations (Ch01-03)

These chapters establish the core pattern: language modeling as next-token prediction, neural networks as parameterized functions, and gradient-based training.

### Chapter 01: Bigram Language Model

**Objectives:**
- Understand language modeling as predicting the next token given context
- Build a bigram model from counting and as a single-layer neural network
- Compute and interpret negative log-likelihood (NLL) loss
- Sample text from a trained model

**Do:**
1. Watch [Makemore Part 1: Bigrams](https://youtu.be/PaCmpygFfXo) (1h57m) — code along
2. Read Jurafsky & Martin [Ch3 §3.1-3.3](https://web.stanford.edu/~jurafsky/slp3/3.pdf) for theoretical grounding
3. **Build from scratch** (without looking at the notebook): implement the bigram counting model, row normalization, sampling, and NLL computation
4. Compare your implementation with the [lecture notebook](https://github.com/karpathy/nn-zero-to-hero/blob/master/lectures/makemore/makemore_part1_bigrams.ipynb)
5. Implement the neural network version of the bigram model (second half of the video)

**Checkpoint:**
- [ ] Your counting-based model generates plausible (if nonsensical) character sequences
- [ ] Your NN-based model converges to the same NLL as the counting model
- [ ] You can explain why NLL and cross-entropy are equivalent in this setting

---

### Chapter 02: Micrograd (Backpropagation)

**Objectives:**
- Understand neural networks as computational graphs
- Implement reverse-mode automatic differentiation from scratch
- Build a working autograd engine in ~100 lines of Python
- Understand gradient descent as the core training algorithm

**Do:**
1. Watch [3Blue1Brown neural network series](https://www.3blue1brown.com/topics/neural-networks) Ch1-4 (~1.5h) for visual intuition
2. Read [CS231n backprop notes](https://cs231n.github.io/optimization-2/) — focus on gate-level gradient patterns
3. Watch [Building micrograd](https://youtu.be/VMj-3S1tku0) (2h25m) — code along, build your own `Value` class
4. Study the [micrograd source](https://github.com/karpathy/micrograd): `engine.py` (~100 lines) and `nn.py` (~50 lines)
5. Run the [demo notebook](https://github.com/karpathy/micrograd/blob/master/demo.ipynb)

**Checkpoint:**
- [ ] You have a working `Value` class that supports +, *, **, relu, and backward()
- [ ] You can train a small MLP on a toy classification task using your autograd
- [ ] You can verify your gradients match PyTorch's autograd on the same computation
- [ ] You can draw a computational graph and manually trace backward through it

**Supplementary:**
- Rumelhart, Hinton, Williams (1986) — ["Learning representations by back-propagating errors"](https://gwern.net/doc/ai/nn/1986-rumelhart-2.pdf) (4 pages, readable)
- [Deep Learning book, Ch 6.5](https://www.deeplearningbook.org/contents/mlp.html) — formal backprop treatment

---

### Chapter 03: N-gram Model (MLP)

**Objectives:**
- Implement an MLP language model following Bengio et al. 2003
- Understand embeddings as learned token representations
- Train with mini-batch gradient descent and evaluate on held-out data
- Diagnose training issues (learning rate, overfitting, underfitting)

**Do:**
1. Read [Bengio et al. 2003](https://www.jmlr.org/papers/volume3/bengio03a/bengio03a.pdf) §1-3 (the model architecture)
2. Watch [Makemore Part 2: MLP](https://youtu.be/TCH_1BHY58I) (1h15m) — code along
3. **Build from scratch**: embedding lookup, hidden layer with tanh, output layer, cross-entropy loss, mini-batch SGD, train/dev/test evaluation
4. Experiment: try embedding dims (2, 10, 20), hidden sizes (50, 100, 200), context lengths (2, 3, 5, 8)
5. Replace `tanh` with GELU (`torch.nn.functional.gelu`) and compare
6. Visualize learned 2D embeddings — do similar characters cluster?

**Checkpoint:**
- [ ] Your MLP model achieves noticeably lower NLL than the bigram model
- [ ] You can explain why embeddings solve the curse of dimensionality
- [ ] Your dev loss is close to (but slightly higher than) train loss
- [ ] Increasing context length improves results (up to a point)

**Optional deep dives** (extends Ch02-03):
- [Makemore Part 3: Activations & BatchNorm](https://youtu.be/P6sfmUTpUmc) (1h55m) — gradient flow diagnostics, batch normalization. *You can skip this now; it becomes required in Ch07.*
- [Makemore Part 4: Backprop Ninja](https://youtu.be/q8SA3rM6ckI) (1h56m) — manual backprop through the full MLP
- [Makemore Part 5: WaveNet](https://youtu.be/t3YJ5hKiMQ0) (56m) — deeper architectures, torch.nn

---

## Part II: The Transformer (Ch04-06)

The core architecture of every modern LLM. These chapters take you from the attention mechanism to a working GPT to its tokenizer.

### Chapters 04-05: Attention & Transformer

**Objectives:**
- Understand self-attention as a learned, content-based routing mechanism (Q/K/V)
- Implement scaled dot-product attention and multi-head attention from scratch
- Build a full GPT decoder: residual connections, layer normalization, feed-forward blocks
- Train a character-level GPT on Shakespeare and generate text
- Understand GPT-2's architectural choices (pre-norm, GELU, weight tying, learned positional embeddings)

**Do:**
1. Watch [3Blue1Brown: "But what is a GPT?"](https://www.youtube.com/watch?v=wjZofJX0v4M) (27m) and ["Attention in transformers"](https://www.youtube.com/watch?v=eMlx5fFNoYc) (26m)
2. Read [Jay Alammar: "The Illustrated Transformer"](https://jalammar.github.io/illustrated-transformer/)
3. Read ["Attention Is All You Need"](https://arxiv.org/abs/1706.03762) §3.2-3.3 (the attention sections)
4. Watch [Let's build GPT](https://www.youtube.com/watch?v=kCc8FmEb1nY) (1h56m) — **code along from scratch**: single-head attention → multi-head → causal mask → feed-forward → residual + layernorm → full GPT. Train on tiny Shakespeare.
5. Study [nanoGPT model.py](https://github.com/karpathy/nanoGPT/blob/master/model.py) (~300 lines) — compare with your implementation
6. Read [Jay Alammar: "The Illustrated GPT-2"](https://jalammar.github.io/illustrated-gpt2/) and the [GPT-2 paper](https://cdn.openai.com/better-language-models/language_models_are_unsupervised_multitask_learners.pdf) §2

**Checkpoint:**
- [ ] Your GPT generates recognizable (if imperfect) Shakespeare after training
- [ ] You can explain why scaling QK^T by 1/sqrt(d_k) matters (softmax saturation)
- [ ] You can explain the difference between pre-norm and post-norm
- [ ] You know the GPT-2 (124M) hyperparameters: 12 layers, 12 heads, 768 embedding dim, 1024 context, GELU activations, learned positional embeddings, weight-tied output projection

**Supplementary:**
- [Harvard NLP: "The Annotated Transformer"](https://nlp.seas.harvard.edu/annotated-transformer/) — full encoder-decoder implementation with commentary
- [Lilian Weng: "Attention? Attention!"](https://lilianweng.github.io/posts/2018-06-24-attention/) — historical context for attention
- [Lilian Weng: "The Transformer Family v2.0"](https://lilianweng.github.io/posts/2023-01-27-the-transformer-family-v2/) — architectural variations survey

---

### Chapter 06: Tokenization

**Objectives:**
- Understand why tokenization matters and how it shapes LLM behavior
- Implement Byte Pair Encoding (BPE) from scratch at the byte level
- Understand Unicode/UTF-8 and how non-English text is tokenized
- Know the common tokenization pitfalls (arithmetic, character counting, whitespace)

**Do:**
1. Watch [Let's build the GPT Tokenizer](https://youtu.be/zduSFxRajkE) (2h13m) — code along
2. Read the [minbpe README](https://github.com/karpathy/minbpe) and [lecture notes](https://github.com/karpathy/minbpe/blob/master/lecture.md)
3. Complete the [minbpe exercises](https://github.com/karpathy/minbpe/blob/master/exercise.md): implement `BasicTokenizer`, then `RegexTokenizer`
4. Use [tiktokenizer.vercel.app](https://tiktokenizer.vercel.app) to compare GPT-2 vs GPT-4 tokenization on: English text, Python code, Chinese text, numbers, emoji
5. Read [Sennrich et al. 2016](https://arxiv.org/abs/1508.07909) for the original BPE-for-NLP paper

**Checkpoint:**
- [ ] Your BasicTokenizer can train a vocabulary, encode text to tokens, and decode back
- [ ] You can explain why "strawberry" counting fails (token boundaries hide characters)
- [ ] You can explain the GPT-2 → GPT-4 tokenizer improvements (case-insensitive contractions, number grouping, whitespace)
- [ ] You understand why BPE operates at the byte level (handles any input, no UNK token)

---

## Part III: Training at Scale (Ch07-10)

These chapters take a working transformer and make it train properly (Ch07) and fast (Ch08-10). This is where you transition from toy models to real training.

### Chapter 07: Optimization

**Objectives:**
- Understand weight initialization and why it matters (Xavier, Kaiming, GPT-2 style)
- Know how Adam and AdamW work and why AdamW is the standard for transformers
- Implement a learning rate schedule (warmup + cosine decay)
- Know the full GPT-2/GPT-3 training recipe

**Do:**
1. Watch [Makemore Part 3: Activations & BatchNorm](https://youtu.be/P6sfmUTpUmc) (1h55m) — gradient flow diagnostics *(required here if you skipped it in Ch03)*
2. Read [Sebastian Ruder: "An overview of gradient descent optimization algorithms"](https://www.ruder.io/optimizing-gradient-descent/) for the conceptual landscape
3. Read the [Adam paper](https://arxiv.org/abs/1412.6980) and [AdamW paper](https://arxiv.org/abs/1711.05101)
4. Watch [Let's reproduce GPT-2 (124M)](https://www.youtube.com/watch?v=l8pRSuU81PU) (4h) — focus on the optimization sections: initialization, AdamW config, LR scheduling, gradient clipping, weight decay parameter groups, batch size via gradient accumulation
5. Study [nanoGPT train.py](https://github.com/karpathy/nanoGPT/blob/master/train.py) — the training loop with all optimizations
6. Read [Karpathy: "A Recipe for Training Neural Networks"](https://karpathy.github.io/2019/04/25/recipe/)

**Checkpoint:**
- [ ] You can write a `get_lr(step)` function implementing warmup + cosine decay
- [ ] You can set up AdamW with separate parameter groups (weight decay for 2D weights, none for biases/layernorm)
- [ ] You know the standard GPT-2 training recipe: lr=6e-4, betas=(0.9, 0.95), wd=0.1, grad_clip=1.0, warmup=700 steps
- [ ] You can explain why AdamW is preferred over Adam with L2 regularization
- [ ] You understand gradient accumulation: how to simulate a large batch size across multiple micro-batches, and the linear scaling rule for adjusting LR with batch size

**Supplementary:**
- [Chinchilla paper](https://arxiv.org/abs/2203.15556) — scaling laws for compute-optimal training

---

### Chapters 08-10: Need for Speed (Device, Precision, Distributed)

**Objectives:**
- Understand CPU vs GPU architecture and why GPUs dominate deep learning
- Know the GPU memory hierarchy and what memory-bound vs compute-bound means
- Implement mixed precision training (BF16) and understand FP16/BF16/TF32/FP8
- Understand DDP (Distributed Data Parallel) and know what ZeRO/FSDP do
- Know the practical hardware landscape and costs

**Do:**
1. Read [Horace He: "Making Deep Learning Go Brrrr From First Principles"](https://horace.io/brrr_intro.html) — **start here**, gives you the mental model for everything
2. Watch [Let's reproduce GPT-2 (124M)](https://www.youtube.com/watch?v=l8pRSuU81PU) (4h) — the hardware optimization sections: GPU kernels, flash attention, mixed precision, DDP
3. Read through [llm.c](https://github.com/karpathy/llm.c): start with `train_gpt2.c` (CPU, pure C) → `train_gpt2_fp32.cu` (CUDA) → `train_gpt2.cu` (fully optimized bf16 + multi-GPU). The [`dev/cuda/`](https://github.com/karpathy/llm.c/blob/master/dev/cuda/README.md) directory is a self-contained CUDA kernel tutorial.
4. Read the [Mixed Precision Training paper](https://arxiv.org/abs/1710.03740) (Micikevicius et al., 2018)
5. Read the [ZeRO paper](https://arxiv.org/abs/1910.02054) — understand the memory analysis and three stages
6. **If you have GPU access**: try PyTorch AMP on a small model — compare FP32, FP16+GradScaler, BF16

**Checkpoint:**
- [ ] You can explain why matrix multiplication is compute-bound but layernorm is memory-bound
- [ ] You know what Tensor Cores are and why lower precision unlocks their performance
- [ ] You can explain DDP in one paragraph (replicate model, split batch, AllReduce gradients)
- [ ] You know the difference between ZeRO Stages 1/2/3 and when each is appropriate
- [ ] You can estimate the cost of training GPT-2 (124M): ~$20 on 8xA100, ~90 minutes

**Supplementary:**
- [NVIDIA CUDA Programming Guide](https://docs.nvidia.com/cuda/cuda-c-programming-guide/) — official reference
- [PyTorch DDP Tutorial](https://docs.pytorch.org/tutorials/intermediate/ddp_tutorial.html)
- [PyTorch FSDP Tutorial](https://docs.pytorch.org/tutorials/intermediate/FSDP_tutorial.html)
- [Tim Dettmers: "Which GPU for Deep Learning"](https://timdettmers.com/2023/01/30/which-gpu-for-deep-learning/)

---

## Part IV: Data and the Storyteller Model (Ch11)

### Chapter 11: Datasets (TinyStories)

**Objectives:**
- Understand why data quality matters more than quantity
- Know the TinyStories dataset: how it was created, its properties, and why it's ideal for this project
- Implement a data loading pipeline (tokenization → binary files → memory-mapped DataLoader)
- Understand synthetic data generation as a training strategy

**Do:**
1. Read the [TinyStories paper](https://arxiv.org/abs/2305.07759) (Eldan & Li, 2023)
2. Load TinyStories in Python: `load_dataset("roneneldan/TinyStories")` — explore the data, read some stories
3. Implement a tokenization pipeline: tokenize with tiktoken, write to binary `.bin` files, load with `np.memmap`
4. Study how [nanoGPT's prepare.py](https://github.com/karpathy/nanoGPT/blob/master/data/openwebtext/prepare.py) handles data
5. Study how [llama2.c's tinystories.py](https://github.com/karpathy/llama2.c/blob/master/tinystories.py) handles data (custom tokenizer, shard-based loading, DDP support)
6. Read the [FineWeb paper](https://arxiv.org/abs/2406.17557) §2-3 — understand the data pipeline: deduplication (MinHash), quality filtering (language model perplexity), and why these steps matter more than dataset size

**Checkpoint:**
- [ ] You have TinyStories tokenized and saved as binary files ready for training
- [ ] You can write a `get_batch()` function that samples random windows from memory-mapped data
- [ ] You can explain how TinyStories was generated (vocabulary curation → prompt construction → GPT-3.5/4 generation)
- [ ] You know the key finding: a 28M model trained on TinyStories outperforms GPT-2 XL (1.5B) on story coherence
- [ ] You can explain why deduplication and quality filtering are critical (duplicate data causes memorization; low-quality data degrades generation quality)

**Supplementary:**
- ["Textbooks Are All You Need"](https://arxiv.org/abs/2306.11644) — the Phi-1 paper extending TinyStories' philosophy to code

---

## Part V: Making It Useful (Ch12-16)

These chapters transform a trained base model into a deployable, interactive application.

### Chapters 12-13: Inference (KV-Cache & Quantization)

**Objectives:**
- Understand why autoregressive generation is slow and how KV-cache eliminates redundant computation
- Know the KV-cache memory formula and its implications for serving
- Understand quantization: PTQ vs QAT, weight-only vs W+A, and the common methods (GPTQ, AWQ, GGUF)
- Know how to run quantized models locally

**Do:**
1. Read [Sebastian Raschka: "KV Cache from Scratch"](https://magazine.sebastianraschka.com/p/coding-the-kv-cache-in-llms)
2. Study KV-cache in [llama2.c](https://github.com/karpathy/llama2.c) — a C implementation with explicit cache management
3. Read the [GQA paper](https://arxiv.org/abs/2305.13245) — grouped-query attention, used in Llama 2/3, Mistral, and Gemma to reduce KV-cache size
4. Read the [GPTQ paper](https://arxiv.org/abs/2210.17323) and [AWQ paper](https://arxiv.org/abs/2306.00978)
5. Read the [QLoRA paper](https://arxiv.org/abs/2305.14314) §3 for NF4 quantization
6. **Hands-on**: Install [Ollama](https://ollama.com) and run a quantized model locally (`ollama run llama3.2`). Try different quantization levels and notice quality differences.
7. Read the [PagedAttention paper](https://arxiv.org/abs/2309.06180) for understanding production serving

**Checkpoint:**
- [ ] You can explain KV-cache in one paragraph: what's cached, why it helps, and its memory cost
- [ ] You can calculate KV-cache memory for a given model (e.g., Llama 2 7B at 4096 tokens ≈ 2 GB in FP16)
- [ ] You can explain GQA: sharing KV heads across query heads to reduce cache memory while preserving most of MHA quality
- [ ] You can explain the difference between GPTQ, AWQ, and GGUF and when to use each
- [ ] You have run a quantized model locally and seen the quality/speed tradeoff firsthand

**Supplementary:**
- [HuggingFace: KV Cache Strategies](https://huggingface.co/docs/transformers/en/kv_cache)
- [NVIDIA: Mastering LLM Techniques — Inference Optimization](https://developer.nvidia.com/blog/mastering-llm-techniques-inference-optimization/)
- [Andrew Chan: "Fast LLM Inference From Scratch"](https://andrewkchan.dev/posts/yalm.html)

---

### Chapters 14-15: Finetuning (SFT & RL)

**Objectives:**
- Understand the pre-training → SFT → RLHF pipeline
- Know what SFT does (teaches format/behavior, not knowledge) and how loss masking works
- Understand LoRA and QLoRA for parameter-efficient finetuning
- Understand RLHF at a conceptual level: reward modeling → PPO → KL penalty
- Understand DPO as a simpler alternative to PPO

**Do:**
1. Watch [Deep Dive into LLMs like ChatGPT](https://www.youtube.com/watch?v=7xTGNNLPyMI) (3h31m) — the SFT and RLHF sections
2. Read the [LoRA paper](https://arxiv.org/abs/2106.09685) — understand low-rank adaptation of attention weights
3. Read the [QLoRA paper](https://arxiv.org/abs/2305.14314) — 4-bit base model + 16-bit LoRA adapters
4. Read the [InstructGPT paper](https://arxiv.org/abs/2203.02155) §2-3 — the original RLHF blueprint
5. Read the [DPO paper](https://arxiv.org/abs/2305.18290) — direct preference optimization without a reward model
6. Study [nanochat](https://github.com/karpathy/nanochat) — Karpathy's full-stack ChatGPT clone with SFT and optional RL
7. Read the [HuggingFace chat templates guide](https://huggingface.co/docs/transformers/en/chat_templating) — understand how training data is formatted with special tokens (`<|im_start|>`, `<|user|>`, etc.) and why consistent formatting between training and inference is critical

**Checkpoint:**
- [ ] You can explain why a base model completes text while a chat model follows instructions
- [ ] You can explain chat templates: how special tokens delimit roles (system/user/assistant) and why mismatched templates break models
- [ ] You can explain LoRA: freeze the base model, train low-rank A and B matrices on the side, merge at inference
- [ ] You can explain the RLHF pipeline: collect preference pairs → train reward model → optimize policy with PPO + KL penalty
- [ ] You can explain DPO's key insight: the reward model can be implicit, optimizing directly from preferences

**Supplementary:**
- [LIMA paper](https://arxiv.org/abs/2305.11206) — "superficial alignment hypothesis": 1000 examples can align a 65B model
- [HuggingFace TRL documentation](https://huggingface.co/docs/trl/) — SFTTrainer, DPOTrainer, PPOTrainer
- [HuggingFace PEFT documentation](https://huggingface.co/docs/peft/) — LoRA configuration guide
- [Constitutional AI paper](https://arxiv.org/abs/2212.08073) — Anthropic's approach to self-supervised alignment

---

### Chapter 16: Deployment (The Storyteller Web App)

**Objectives:**
- Serve a trained model through a REST API (OpenAI-compatible)
- Build a simple web frontend for interactive story generation
- Understand SSE (Server-Sent Events) for streaming token-by-token output
- Put the full Storyteller pipeline together

**Do:**
1. Study [nanochat](https://github.com/karpathy/nanochat) — has both CLI and web UI serving
2. Study [llama2.c](https://github.com/karpathy/llama2.c) — minimal C inference deployment
3. Build a FastAPI server that loads your trained model and serves an `/v1/chat/completions` endpoint with streaming
4. Build a simple frontend (React, Gradio, or plain HTML+JS) that connects to your API and displays streaming output
5. Watch [How I Use LLMs](https://www.youtube.com/watch?v=EWvNQjAaOHw) (2h11m) — practical LLM ecosystem context

**Checkpoint:**
- [ ] You have a running API server that accepts a prompt and streams back story text
- [ ] You have a web UI where you can type a story prompt and watch the story appear token by token
- [ ] You can explain the prefill vs decode phases and why streaming matters for UX

**Supplementary:**
- [FastAPI documentation](https://fastapi.tiangolo.com/)
- [Gradio documentation](https://www.gradio.app/docs/)
- [vLLM](https://github.com/vllm-project/vllm) — production-grade serving with PagedAttention
- [OpenAI API Reference](https://platform.openai.com/docs/api-reference/chat) — the de facto standard API format

---

## Part VI: The Final Chapter (Ch17)

### Chapter 17: Multimodal (Illustration)

This is the biggest gap in Karpathy's existing materials. No dedicated video or repo covers VQ-VAE, diffusion, or image generation. This chapter relies entirely on external resources.

**Objectives:**
- Understand how images can be tokenized into discrete codes (VQ-VAE, VQ-GAN)
- Understand diffusion models at a conceptual level (forward noising, reverse denoising)
- Know how text conditions image generation (CLIP text encoder, classifier-free guidance)
- Know how Diffusion Transformers (DiT) replaced U-Nets in modern image generation
- Add illustration capability to the Storyteller: generate an image from a story

**Do:**
1. Read [Lilian Weng: "What are Diffusion Models?"](https://lilianweng.github.io/posts/2021-07-11-diffusion-models/)
2. Read the [VQ-VAE paper](https://arxiv.org/abs/1711.00937) (van den Oord et al., 2017) — focus on the vector quantization mechanism
3. Read the [VQ-GAN paper](https://arxiv.org/abs/2012.09841) — adding adversarial training for sharper images
4. Read [Jay Alammar: "The Illustrated Stable Diffusion"](https://jalammar.github.io/illustrated-stable-diffusion/) — bridges the gap between theory and the HuggingFace API
5. Read the [CLIP paper](https://arxiv.org/abs/2103.00020) §2 — how text and images are embedded into a shared space (this is how text-to-image models understand prompts)
6. Read the [Diffusion Transformer (DiT) paper](https://arxiv.org/abs/2212.09748) — replacing U-Nets with transformers for diffusion
7. Read [Lilian Weng: "Autoencoder"](https://lilianweng.github.io/posts/2018-08-12-vae/) for VAE/VQ-VAE foundations
8. Use [HuggingFace Diffusers](https://huggingface.co/docs/diffusers/) to generate images from text (Stable Diffusion or FLUX). Experiment with the `guidance_scale` parameter to understand classifier-free guidance.
9. Integrate image generation into the Storyteller: after generating a story, produce an illustration

**Checkpoint:**
- [ ] You can explain VQ-VAE: encoder → continuous latents → nearest-codebook-entry quantization → decoder
- [ ] You can explain diffusion: gradually add noise (forward), learn to reverse the process (backward), generate from pure noise
- [ ] You can explain classifier-free guidance: jointly training with and without conditioning, interpolating at inference to control prompt adherence (`guidance_scale`)
- [ ] You can explain CLIP's role: encoding text prompts into the same embedding space as images so the diffusion model knows what to generate
- [ ] You can explain why DiT matters: transformers scale better than U-Nets, enabling models like FLUX and Stable Diffusion 3
- [ ] Your Storyteller can generate a story AND produce an illustration for it

**Supplementary:**
- [DDPM paper](https://arxiv.org/abs/2006.11239) — "Denoising Diffusion Probabilistic Models" (Ho et al., 2020)
- [Stable Diffusion paper](https://arxiv.org/abs/2112.10752) — "High-Resolution Image Synthesis with Latent Diffusion Models"
- [HuggingFace Diffusers tutorials](https://huggingface.co/docs/diffusers/en/tutorials/tutorial_overview)
- [DALL-E paper](https://arxiv.org/abs/2102.12092) — the original text-to-image transformer using discrete tokens

---

## Build Milestones

These are the tangible artifacts you produce along the way:

| Milestone | After Chapter | What You Build |
|---|---|---|
| **Bigram model** | Ch01 | Character-level bigram language model (counting + neural network) |
| **Micrograd** | Ch02 | Your own autograd engine (~100 lines) |
| **MLP language model** | Ch03 | Bengio-style MLP that generates better names than bigrams |
| **Your GPT** | Ch04-05 | A transformer trained on Shakespeare that generates passable text |
| **Your tokenizer** | Ch06 | A BPE tokenizer that can encode/decode arbitrary text |
| **Trained Storyteller base model** | Ch07-11 | A GPT trained on TinyStories that generates coherent children's stories |
| **Optimized training** | Ch08-10 | (If GPU available) The same model trained faster with mixed precision and/or multi-GPU |
| **Local inference** | Ch12-13 | Your model running efficiently with KV-cache; experience with quantized models via Ollama |
| **Chat Storyteller** | Ch14-15 | Your model fine-tuned to follow story prompts conversationally |
| **Storyteller web app** | Ch16 | A web app where users type prompts and get streaming stories |
| **Illustrated Storyteller** | Ch17 | The web app now illustrates stories with generated images |

---

## Key Karpathy Resources (Quick Reference)

### Video Playlist (in curriculum order)
1. [Makemore Part 1: Bigrams](https://youtu.be/PaCmpygFfXo) (1h57m) — Ch01
2. [Building micrograd](https://youtu.be/VMj-3S1tku0) (2h25m) — Ch02
3. [Makemore Part 2: MLP](https://youtu.be/TCH_1BHY58I) (1h15m) — Ch03
4. [Makemore Part 3: Activations & BatchNorm](https://youtu.be/P6sfmUTpUmc) (1h55m) — Ch03/07
5. [Makemore Part 4: Backprop Ninja](https://youtu.be/q8SA3rM6ckI) (1h56m) — Ch02/03
6. [Makemore Part 5: WaveNet](https://youtu.be/t3YJ5hKiMQ0) (56m) — Ch03
7. [Let's build GPT](https://www.youtube.com/watch?v=kCc8FmEb1nY) (1h56m) — Ch04-05
8. [Let's build the GPT Tokenizer](https://youtu.be/zduSFxRajkE) (2h13m) — Ch06
9. [Let's reproduce GPT-2 (124M)](https://www.youtube.com/watch?v=l8pRSuU81PU) (4h) — Ch07-10
10. [Deep Dive into LLMs](https://www.youtube.com/watch?v=7xTGNNLPyMI) (3h31m) — Ch14-15
11. [How I Use LLMs](https://www.youtube.com/watch?v=EWvNQjAaOHw) (2h11m) — Ch16

### Key Repos
- [micrograd](https://github.com/karpathy/micrograd) — Ch02
- [makemore](https://github.com/karpathy/makemore) — Ch01, Ch03
- [nn-zero-to-hero](https://github.com/karpathy/nn-zero-to-hero) — lecture notebooks for Ch01-06
- [minbpe](https://github.com/karpathy/minbpe) — Ch06
- [nanoGPT](https://github.com/karpathy/nanoGPT) — Ch04-05, Ch07
- [build-nanogpt](https://github.com/karpathy/build-nanogpt) — Ch07-10
- [llm.c](https://github.com/karpathy/llm.c) — Ch08-10
- [llama2.c](https://github.com/karpathy/llama2.c) — Ch12-13, Ch16
- [nanochat](https://github.com/karpathy/nanochat) — Ch14-16

### Essential Blog Posts
- [A Recipe for Training Neural Networks](https://karpathy.github.io/2019/04/25/recipe/) — debugging methodology
- [The Unreasonable Effectiveness of RNNs](https://karpathy.github.io/2015/05/21/rnn-effectiveness/) — language modeling foundations
- [Software 2.0](https://karpathy.medium.com/software-2-0-a64152b37c35) — philosophical framing

---

## Coverage Notes

Based on the [resource map gap analysis](research/00-karpathy-resource-map.md):

- **Ch01-07**: Excellent Karpathy coverage. Follow his materials closely.
- **Ch08-10**: Good coverage via "Reproduce GPT-2" video and llm.c. Some supplementation for ZeRO/FSDP.
- **Ch11**: Moderate. TinyStories is well-documented; data engineering needs external sources.
- **Ch12-13**: Moderate. Implemented in llama2.c code but no dedicated video explanation. External resources essential.
- **Ch14-15**: Good for SFT via nanochat and "Deep Dive" video. RL/RLHF needs papers and TRL.
- **Ch16**: Good via nanochat's web UI. Standard web dev knowledge fills the gaps.
- **Ch17**: Weak. Entirely external sources. Biggest original content needed.
