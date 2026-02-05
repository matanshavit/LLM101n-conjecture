# Karpathy Resource Map for LLM101n

> Comprehensive mapping of Andrej Karpathy's educational resources to the 17-chapter LLM101n syllabus.
> Last updated: 2026-02-05

---

## Table of Contents

1. [LLM101n Syllabus Overview](#1-llm101n-syllabus-overview)
2. [YouTube Videos](#2-youtube-videos)
3. [GitHub Repositories](#3-github-repositories)
4. [Blog Posts](#4-blog-posts)
5. [Stanford CS231n](#5-stanford-cs231n)
6. [Eureka Labs](#6-eureka-labs)
7. [Chapter-by-Chapter Mapping Table](#7-chapter-by-chapter-mapping-table)
8. [Coverage Gap Analysis](#8-coverage-gap-analysis)

---

## 1. LLM101n Syllabus Overview

LLM101n ("Let's build a Storyteller") is an undergraduate-level course designed by Karpathy to guide students through building their own AI, from scratch. The repository is at [github.com/karpathy/LLM101n](https://github.com/karpathy/LLM101n) and is currently archived pending course development via Eureka Labs.

| Ch | Title | Subtopics |
|----|-------|-----------|
| 01 | Bigram Language Model | Language modeling |
| 02 | Micrograd | Machine learning, backpropagation |
| 03 | N-gram model | Multi-layer perceptron, matmul, gelu |
| 04 | Attention | Attention, softmax, positional encoder |
| 05 | Transformer | Transformer, residual, layernorm, GPT-2 |
| 06 | Tokenization | minBPE, byte pair encoding |
| 07 | Optimization | Initialization, optimization, AdamW |
| 08 | Need for Speed I: Device | Device, CPU, GPU |
| 09 | Need for Speed II: Precision | Mixed precision training, fp16, bf16, fp8 |
| 10 | Need for Speed III: Distributed | Distributed optimization, DDP, ZeRO |
| 11 | Datasets | Datasets, data loading, synthetic data generation |
| 12 | Inference I: kv-cache | kv-cache |
| 13 | Inference II: Quantization | Quantization |
| 14 | Finetuning I: SFT | Supervised finetuning, PEFT, LoRA, chat |
| 15 | Finetuning II: RL | Reinforcement learning, RLHF, PPO, DPO |
| 16 | Deployment | API, web app |
| 17 | Multimodal | VQVAE, diffusion transformer |

---

## 2. YouTube Videos

### 2A. Neural Networks: Zero to Hero Series

The core technical lecture series. All videos build incrementally and are available on the [official playlist](https://www.youtube.com/playlist?list=PLAqhIrjkxbuWI23v9cThsA9GvCAUhRvKZ).

#### Video 1: The spelled-out intro to neural networks and backpropagation: building micrograd

| Field | Value |
|-------|-------|
| **URL** | https://youtu.be/VMj-3S1tku0 |
| **Duration** | 2h 25m |
| **Date** | Aug 2022 |
| **Chapter Mapping** | **Ch02** (Micrograd) -- primary. Also relevant to **Ch07** (Optimization basics). |
| **Content** | Builds a complete scalar-valued autograd engine (micrograd) from scratch. Covers backpropagation, chain rule, computational graphs, gradient descent. Only requires basic Python and high school calculus. Implements a small neural network library on top. |

#### Video 2: The spelled-out intro to language modeling: building makemore

| Field | Value |
|-------|-------|
| **URL** | https://youtu.be/PaCmpygFfXo |
| **Duration** | 1h 57m |
| **Date** | Sep 2022 |
| **Chapter Mapping** | **Ch01** (Bigram) -- primary. |
| **Content** | Implements a bigram character-level language model. Introduces PyTorch tensors, the complete language modeling framework (training, sampling, loss evaluation with negative log-likelihood), and counting-based approaches vs neural network approaches. |

#### Video 3: Building makemore Part 2: MLP

| Field | Value |
|-------|-------|
| **URL** | https://youtu.be/TCH_1BHY58I |
| **Duration** | 1h 15m |
| **Date** | Oct 2022 |
| **Chapter Mapping** | **Ch03** (N-gram/MLP) -- primary. Also relevant to **Ch07** (Optimization). |
| **Content** | Implements the MLP language model from Bengio et al. (2003). Covers embeddings, hidden layers, train/dev/test splits, hyperparameter tuning, learning rate schedules, and under/overfitting. |

#### Video 4: Building makemore Part 3: Activations & Gradients, BatchNorm

| Field | Value |
|-------|-------|
| **URL** | https://youtu.be/P6sfmUTpUmc |
| **Duration** | 1h 55m |
| **Date** | Nov 2022 |
| **Chapter Mapping** | **Ch07** (Optimization) -- primary. Also **Ch03** (MLP internals). |
| **Content** | Deep dive into MLP internals: activation statistics, gradient flow, dead neurons, vanishing/exploding gradients. Introduces Batch Normalization, Kaiming initialization. Diagnostic tools and visualization. |

#### Video 5: Building makemore Part 4: Becoming a Backprop Ninja

| Field | Value |
|-------|-------|
| **URL** | https://youtu.be/q8SA3rM6ckI |
| **Duration** | 1h 56m |
| **Date** | Dec 2022 |
| **Chapter Mapping** | **Ch02** (Micrograd/backprop) -- reinforcement. Also **Ch07** (Optimization). |
| **Content** | Manual backpropagation through a 2-layer MLP without using autograd. Builds deep intuition about how gradients flow through every operation (cross-entropy, batch norm, linear layers, tanh). |

#### Video 6: Building makemore Part 5: Building a WaveNet

| Field | Value |
|-------|-------|
| **URL** | https://youtu.be/t3YJ5hKiMQ0 |
| **Duration** | 56m |
| **Date** | Jan 2023 |
| **Chapter Mapping** | **Ch03** (N-gram/MLP advanced architectures). Also **Ch05** (Transformer -- as architectural precursor). |
| **Content** | Builds a tree-structured (dilated causal) deep network inspired by WaveNet. Explores deeper architectures, torch.nn module usage, and typical deep learning development practices. |

#### Video 7: Let's build GPT: from scratch, in code, spelled out

| Field | Value |
|-------|-------|
| **URL** | https://www.youtube.com/watch?v=kCc8FmEb1nY |
| **Duration** | 1h 56m |
| **Date** | Jan 2023 |
| **Chapter Mapping** | **Ch04** (Attention) -- primary. **Ch05** (Transformer) -- primary. Also **Ch01** (starts with bigram baseline). |
| **Content** | Builds a GPT from scratch following "Attention is All You Need" and GPT-2/GPT-3 architecture. Covers self-attention (single-head and multi-head), key/query/value, masked attention, feed-forward layers, residual connections, layer normalization, and the full Transformer decoder. Trains on Shakespeare. |

#### Video 8: Let's build the GPT Tokenizer

| Field | Value |
|-------|-------|
| **URL** | https://youtu.be/zduSFxRajkE |
| **Duration** | 2h 13m |
| **Date** | Feb 2024 |
| **Chapter Mapping** | **Ch06** (Tokenization) -- primary. |
| **Content** | Builds a GPT tokenizer from scratch using Byte Pair Encoding (BPE). Covers Unicode, UTF-8 encoding, the BPE algorithm, regex-based pre-tokenization, special tokens, and how tokenization affects LLM behavior (spacing, arithmetic, non-English languages). Companion to the minbpe repository. |

#### Video 9: Let's reproduce GPT-2 (124M)

| Field | Value |
|-------|-------|
| **URL** | https://www.youtube.com/watch?v=l8pRSuU81PU |
| **Duration** | ~4h |
| **Date** | Jun 2024 |
| **Chapter Mapping** | **Ch05** (Transformer), **Ch07** (Optimization), **Ch08** (Device/GPU), **Ch09** (Precision), **Ch10** (Distributed) -- all primary. Also touches **Ch11** (Datasets). |
| **Content** | The most comprehensive single video. Starts from an empty file and reproduces GPT-2 (124M). Covers: model architecture, weight loading from HuggingFace, training loop optimization, GPU kernel efficiency (flash attention, nice numbers), mixed precision (TF32, BF16), gradient accumulation, DDP (Distributed Data Parallel), learning rate scheduling, weight decay, hyperparameter settings from GPT-2 and GPT-3 papers, and HellaSwag evaluation. Companion to the build-nanogpt repository. |

### 2B. Standalone Lectures

#### Deep Dive into LLMs like ChatGPT

| Field | Value |
|-------|-------|
| **URL** | https://www.youtube.com/watch?v=7xTGNNLPyMI |
| **Duration** | 3h 31m |
| **Date** | Feb 2025 |
| **Chapter Mapping** | Broad overview touching **Ch05** (Transformer), **Ch06** (Tokenization), **Ch11** (Datasets), **Ch14** (SFT), **Ch15** (RL/RLHF). |
| **Content** | General-audience deep dive covering the full LLM training stack: pretraining (data, tokenization, Transformer I/O and internals, GPT-2 training, Llama 3.1 base model), supervised finetuning (conversation data, "LLM psychology" -- hallucinations, tool use, knowledge vs working memory), and reinforcement learning (DeepSeek-R1, AlphaGo, RLHF). Excellent conceptual overview of the entire pipeline. |

#### How I Use LLMs

| Field | Value |
|-------|-------|
| **URL** | https://www.youtube.com/watch?v=EWvNQjAaOHw |
| **Duration** | 2h 11m |
| **Date** | Feb 2025 |
| **Chapter Mapping** | **Ch16** (Deployment/practical usage). Tangentially **Ch17** (Multimodal). |
| **Content** | Practical guide to the LLM ecosystem. Covers: ChatGPT under the hood, model selection and pricing, thinking models, tool use (internet search, deep research), file uploads, Python interpreter, Claude Artifacts, code writing with Cursor, audio I/O, advanced voice mode, NotebookLM, image input/OCR, image output (DALL-E, Ideogram). The "LLM council" approach to comparing models. |

#### Intro to Large Language Models

| Field | Value |
|-------|-------|
| **URL** | https://www.youtube.com/watch?v=zjkBMFhNj_g |
| **Duration** | ~1h |
| **Date** | Nov 2023 |
| **Chapter Mapping** | General overview, light touch on **Ch05**, **Ch14**, **Ch15**, **Ch16**. |
| **Content** | General-audience 1-hour talk introducing LLMs: what they are, how they work at a high level, scaling laws, future directions, security considerations (prompt injection, jailbreaking). A lighter precursor to the "Deep Dive" video. |

### 2C. Video Summary Table

| # | Video Title | Duration | Primary Chapters | Year |
|---|------------|----------|-------------------|------|
| 1 | Building micrograd | 2h 25m | Ch02, Ch07 | 2022 |
| 2 | Makemore Part 1: Bigrams | 1h 57m | Ch01 | 2022 |
| 3 | Makemore Part 2: MLP | 1h 15m | Ch03, Ch07 | 2022 |
| 4 | Makemore Part 3: Activations & BatchNorm | 1h 55m | Ch07, Ch03 | 2022 |
| 5 | Makemore Part 4: Backprop Ninja | 1h 56m | Ch02, Ch07 | 2022 |
| 6 | Makemore Part 5: WaveNet | 56m | Ch03, Ch05 | 2023 |
| 7 | Let's build GPT | 1h 56m | Ch04, Ch05 | 2023 |
| 8 | GPT Tokenizer | 2h 13m | Ch06 | 2024 |
| 9 | Reproduce GPT-2 (124M) | ~4h | Ch05, Ch07-Ch10, Ch11 | 2024 |
| 10 | Deep Dive into LLMs | 3h 31m | Ch05, Ch06, Ch11, Ch14, Ch15 | 2025 |
| 11 | How I Use LLMs | 2h 11m | Ch16, Ch17 | 2025 |
| 12 | Intro to LLMs | ~1h | General overview | 2023 |

**Total video runtime: ~25+ hours of educational content.**

---

## 3. GitHub Repositories

### 3A. Core Educational Repositories

#### micrograd
| Field | Value |
|-------|-------|
| **URL** | https://github.com/karpathy/micrograd |
| **Stars** | ~14.6k |
| **Language** | Python (Jupyter Notebook) |
| **Chapter Mapping** | **Ch02** (Micrograd) |
| **Description** | A tiny scalar-valued autograd engine with a PyTorch-like neural network library built on top. Implements backpropagation over a dynamically built DAG. The entire engine is ~100 lines. Companion to Video 1. |

#### makemore
| Field | Value |
|-------|-------|
| **URL** | https://github.com/karpathy/makemore |
| **Stars** | ~3.3k |
| **Language** | Python |
| **Chapter Mapping** | **Ch01** (Bigram), **Ch03** (N-gram/MLP) |
| **Description** | An autoregressive character-level language model. One hackable file supporting models from bigrams all the way to a Transformer (as in GPT). Takes a text file where each line is a training example and generates more like it. Companion to Videos 2-6. |

#### nn-zero-to-hero
| Field | Value |
|-------|-------|
| **URL** | https://github.com/karpathy/nn-zero-to-hero |
| **Stars** | ~12k |
| **Language** | Jupyter Notebook |
| **Chapter Mapping** | **Ch01-Ch06** (all notebooks) |
| **Description** | The official repository for the "Neural Networks: Zero to Hero" YouTube series. Contains all Jupyter notebooks built during the video lectures, organized in the `lectures/` directory. The canonical code companion to the entire Zero to Hero series. |

#### minbpe
| Field | Value |
|-------|-------|
| **URL** | https://github.com/karpathy/minbpe |
| **Stars** | ~10.3k |
| **Language** | Python |
| **Chapter Mapping** | **Ch06** (Tokenization) |
| **Description** | Minimal, clean code for the (byte-level) Byte Pair Encoding (BPE) algorithm commonly used in LLM tokenization. Includes BasicTokenizer, RegexTokenizer, and GPT4Tokenizer implementations. Each can train, encode, and decode. Thoroughly commented. Companion to Video 8. |

#### build-nanogpt
| Field | Value |
|-------|-------|
| **URL** | https://github.com/karpathy/build-nanogpt |
| **Stars** | ~10k+ |
| **Language** | Python |
| **Chapter Mapping** | **Ch05** (Transformer), **Ch07** (Optimization), **Ch08** (Device/GPU), **Ch09** (Precision), **Ch10** (Distributed) |
| **Description** | From-scratch reproduction of GPT-2 (124M) in code. Git commits kept deliberately clean and step-by-step so one can walk through the entire history. Covers architecture, optimization, GPU kernels, mixed precision, and DDP. Companion to Video 9 ("Let's reproduce GPT-2"). |

#### nanoGPT
| Field | Value |
|-------|-------|
| **URL** | https://github.com/karpathy/nanoGPT |
| **Stars** | ~52.7k |
| **Language** | Python |
| **Chapter Mapping** | **Ch05** (Transformer), **Ch07** (Optimization), **Ch08** (Device) |
| **Description** | The simplest, fastest repository for training/finetuning medium-sized GPTs. ~300-line training loop (train.py) and ~300-line model definition (model.py). Can optionally load GPT-2 weights from OpenAI. The predecessor to nanochat and the polished version of build-nanogpt. |

### 3B. Advanced / Systems Repositories

#### llm.c
| Field | Value |
|-------|-------|
| **URL** | https://github.com/karpathy/llm.c |
| **Stars** | ~28.8k |
| **Language** | C / CUDA |
| **Chapter Mapping** | **Ch08** (Device/GPU), **Ch09** (Precision), **Ch10** (Distributed) |
| **Description** | LLM training in simple, raw C/CUDA. No PyTorch, no Python -- just direct GPU programming. Reproduces GPT-2 and GPT-3 models. Extremely relevant for understanding low-level GPU computation, memory management, CUDA kernels, mixed precision at the hardware level. |

#### llama2.c
| Field | Value |
|-------|-------|
| **URL** | https://github.com/karpathy/llama2.c |
| **Stars** | ~19.2k |
| **Language** | C |
| **Chapter Mapping** | **Ch12** (kv-cache), **Ch13** (Quantization), **Ch16** (Deployment) |
| **Description** | Inference of Llama 2 in one file of pure C with no dependencies. Implements the full Llama 2 architecture including kv-cache, and supports quantized models. Hard-codes the architecture to keep things minimal and educational. Demonstrates efficient inference and deployment. |

#### nanochat
| Field | Value |
|-------|-------|
| **URL** | https://github.com/karpathy/nanochat |
| **Stars** | ~42.3k |
| **Language** | Python |
| **Chapter Mapping** | **Ch05-Ch16** (nearly all chapters -- the most comprehensive single repo) |
| **Description** | "The best ChatGPT that $100 can buy." A full-stack, minimal, from-scratch training and inference pipeline for a ChatGPT clone. Covers: tokenization, base pretraining, mid-training, supervised finetuning (SFT), optional RL (GSM8K), evaluation, and serving (CLI + web UI). Single-script "speedrun" that executes the complete loop. Trainable in ~4 hours on 8xH100 for ~$73-100. Designed to run on a single GPU node with minimal, hackable code. |

### 3C. Repository Summary Table

| Repository | Stars | Primary Chapters | Key Value |
|------------|-------|-------------------|-----------|
| micrograd | 14.6k | Ch02 | Autograd from scratch |
| makemore | 3.3k | Ch01, Ch03 | Character-level LM, bigram to MLP |
| nn-zero-to-hero | 12k | Ch01-Ch06 | Lecture notebooks |
| minbpe | 10.3k | Ch06 | BPE tokenizer from scratch |
| build-nanogpt | 10k+ | Ch05, Ch07-Ch10 | GPT-2 reproduction, step-by-step |
| nanoGPT | 52.7k | Ch05, Ch07-Ch08 | Clean GPT training/finetuning |
| llm.c | 28.8k | Ch08-Ch10 | C/CUDA LLM training |
| llama2.c | 19.2k | Ch12, Ch13, Ch16 | C inference with kv-cache + quantization |
| nanochat | 42.3k | Ch05-Ch16 | Full-stack ChatGPT clone |

---

## 4. Blog Posts

### 4A. karpathy.github.io (Primary Blog)

#### The Unreasonable Effectiveness of Recurrent Neural Networks (2015)

| Field | Value |
|-------|-------|
| **URL** | https://karpathy.github.io/2015/05/21/rnn-effectiveness/ |
| **Chapter Mapping** | **Ch01** (Language modeling concepts), **Ch03** (Sequential models) |
| **Content** | Seminal blog post demonstrating character-level RNN language models that learn to generate Shakespeare, LaTeX, C code, and more. Introduces the concept of character-level language modeling that is foundational to the makemore series. Includes the famous "min-char-rnn" (~100 lines of Python). |

#### A Recipe for Training Neural Networks (2019)

| Field | Value |
|-------|-------|
| **URL** | https://karpathy.github.io/2019/04/25/recipe/ |
| **Chapter Mapping** | **Ch07** (Optimization) -- primary. Broadly applicable to all chapters. |
| **Content** | Practical guide to the process of training neural networks. Covers: start simple, don't trust defaults, visualize everything, overfit first then regularize, tune hyperparameters carefully. A structured methodology for debugging and improving models. Essential reading for anyone actually training models. |

#### Hacker's Guide to Neural Networks (2014)

| Field | Value |
|-------|-------|
| **URL** | https://karpathy.github.io/neuralnets/ |
| **Chapter Mapping** | **Ch02** (Micrograd -- conceptual precursor) |
| **Content** | Early tutorial developing neural network concepts from a "hacker's perspective" -- code and physical intuition over math. Covers circuits, backpropagation, machine learning basics. Karpathy himself notes this is now outdated in favor of CS231n materials and the Zero to Hero series. |

#### What a Deep Neural Network thinks about your #selfie (2015)

| Field | Value |
|-------|-------|
| **URL** | https://karpathy.github.io/2015/10/25/selfie/ |
| **Chapter Mapping** | Tangential (computer vision, not directly LLM-related) |

#### Breaking Linear Classifiers on ImageNet (2015)

| Field | Value |
|-------|-------|
| **URL** | https://karpathy.github.io/2015/03/30/breaking-convnets/ |
| **Chapter Mapping** | Tangential (adversarial examples, computer vision) |

#### A from-scratch tour of Bitcoin in Python (2021)

| Field | Value |
|-------|-------|
| **URL** | https://karpathy.github.io/2021/06/21/blockchain/ |
| **Chapter Mapping** | Not directly relevant, but demonstrates Karpathy's pedagogical style |

### 4B. Medium Blog (karpathy.medium.com)

#### Software 2.0 (2017)

| Field | Value |
|-------|-------|
| **URL** | https://karpathy.medium.com/software-2-0-a64152b37c35 |
| **Chapter Mapping** | Philosophical framing for the entire course |
| **Content** | Argues that neural networks represent a fundamental shift in how we develop software -- from explicit code (Software 1.0) to learned weights (Software 2.0). Provides the intellectual backdrop for why building LLMs from scratch matters. |

### 4C. Key Blog Posts Summary

| Post | Year | Primary Chapters | Why It Matters |
|------|------|-------------------|----------------|
| Unreasonable Effectiveness of RNNs | 2015 | Ch01, Ch03 | Foundational language modeling concepts |
| A Recipe for Training Neural Nets | 2019 | Ch07 (all) | Practical training methodology |
| Hacker's Guide to Neural Nets | 2014 | Ch02 | Conceptual precursor to micrograd |
| Software 2.0 | 2017 | All | Philosophical framing |

---

## 5. Stanford CS231n

### Overview

| Field | Value |
|-------|-------|
| **Course** | CS231n: Convolutional Neural Networks for Visual Recognition (later renamed "Deep Learning for Computer Vision") |
| **Role** | Karpathy designed the course during his PhD (2011-2015), co-taught with Fei-Fei Li in 2015-2016 |
| **Course Website** | https://cs231n.stanford.edu/ |
| **Course Notes** | https://cs231n.github.io/ |
| **Lecture Videos** | Winter 2016 lectures were recorded; originally on YouTube but later taken down (available on archive.org). The 2017 Spring version with Justin Johnson and Serena Yeung is still available on YouTube. |

### Relevance to LLM101n

CS231n is focused on computer vision, not language models, but several foundational topics carry over directly:

| CS231n Topic | LLM101n Chapter |
|-------------|-----------------|
| Backpropagation, computational graphs | Ch02 (Micrograd) |
| Loss functions, optimization (SGD, Adam) | Ch07 (Optimization) |
| Batch normalization, initialization | Ch07 (Optimization) |
| Neural network architectures (layers, activations) | Ch03 (MLP), Ch05 (Transformer) |
| Training methodology, regularization | Ch07 (Optimization) |
| GPU usage, efficient training | Ch08 (Device) |
| Transfer learning, fine-tuning | Ch14 (SFT) |

### Key CS231n Resources

- **Course notes on backpropagation**: https://cs231n.github.io/optimization-2/ -- directly relevant to Ch02
- **Course notes on neural networks**: https://cs231n.github.io/neural-networks-1/ through neural-networks-3/ -- relevant to Ch03, Ch07
- **Course notes on optimization**: https://cs231n.github.io/neural-networks-3/ -- relevant to Ch07
- **ConvNetJS**: https://cs.stanford.edu/people/karpathy/convnetjs/ -- browser-based deep learning demos

---

## 6. Eureka Labs

### Overview

| Field | Value |
|-------|-------|
| **Website** | https://eurekalabs.ai/ |
| **Founded** | July 2024 |
| **Founder** | Andrej Karpathy |
| **Mission** | An "AI-native school" where human expert-written course materials are scaled with AI Teaching Assistants |

### Key Details

- **Announced** July 16, 2024 on X (formerly Twitter), after Karpathy's departure from OpenAI.
- **Vision**: "Teacher + AI symbiosis" -- real teachers design course materials, AI Teaching Assistants help guide students through them at scale.
- **First Product**: LLM101n is the flagship course. An undergraduate-level class where students train their own AI from scratch.
- **Business Model**: Course content expected to be free and permissively licensed. Revenue from running digital and physical cohorts, and potentially from the AI TA platform.
- **Current Status**: LLM101n repository is archived on GitHub, pending course development. No public timeline has been given for launch.
- **Context**: Karpathy has stated that all of his prior work combining AI and education was "part-time, as side quests" to his main jobs at OpenAI and Tesla. Eureka Labs represents his full-time commitment to this intersection.

### Implications for This Project

Since Eureka Labs has not yet released the official LLM101n course materials, our recreation project has an opportunity to build ahead of the official release while using Karpathy's extensive existing resources (Zero to Hero, repos, blog posts) as the foundation. When the official course launches, our materials can be compared and supplemented.

---

## 7. Chapter-by-Chapter Mapping Table

This is the central reference table. For each chapter, it lists every Karpathy resource that provides relevant coverage, rated by depth.

**Coverage Legend:**
- **PRIMARY** = The resource is a direct, comprehensive treatment of the chapter topic
- **STRONG** = The resource covers the topic substantially, though it may not be the main focus
- **PARTIAL** = The resource touches on the topic or covers it tangentially
- **NONE** = No meaningful coverage

---

### Ch01: Bigram Language Model

| Resource | Type | Coverage | Notes |
|----------|------|----------|-------|
| Makemore Part 1 (Video 2) | Video | **PRIMARY** | Builds bigram model from scratch in PyTorch |
| Let's build GPT (Video 7) | Video | **STRONG** | Starts with bigram baseline before building Transformer |
| makemore (repo) | GitHub | **PRIMARY** | Includes bigram implementation |
| nn-zero-to-hero (repo) | GitHub | **PRIMARY** | Contains lecture notebook |
| Unreasonable Effectiveness of RNNs | Blog | **PARTIAL** | Character-level LM concepts |
| Deep Dive into LLMs | Video | **PARTIAL** | Mentions language modeling basics |

### Ch02: Micrograd (Backpropagation)

| Resource | Type | Coverage | Notes |
|----------|------|----------|-------|
| Building micrograd (Video 1) | Video | **PRIMARY** | Builds autograd engine from scratch |
| Makemore Part 4: Backprop Ninja (Video 5) | Video | **PRIMARY** | Manual backprop through entire MLP |
| micrograd (repo) | GitHub | **PRIMARY** | Complete autograd engine, ~100 lines |
| nn-zero-to-hero (repo) | GitHub | **PRIMARY** | Contains lecture notebooks |
| Hacker's Guide to Neural Nets | Blog | **PARTIAL** | Conceptual precursor |
| CS231n backprop notes | Course | **STRONG** | Detailed backprop explanation |

### Ch03: N-gram model / MLP

| Resource | Type | Coverage | Notes |
|----------|------|----------|-------|
| Makemore Part 2: MLP (Video 3) | Video | **PRIMARY** | Implements Bengio et al. MLP |
| Makemore Part 3: Activations (Video 4) | Video | **STRONG** | MLP internals, BatchNorm |
| Makemore Part 5: WaveNet (Video 6) | Video | **STRONG** | Deeper architectures, torch.nn |
| makemore (repo) | GitHub | **PRIMARY** | Contains MLP implementation |
| nn-zero-to-hero (repo) | GitHub | **PRIMARY** | Contains lecture notebooks |
| Unreasonable Effectiveness of RNNs | Blog | **PARTIAL** | Sequential model concepts |

### Ch04: Attention

| Resource | Type | Coverage | Notes |
|----------|------|----------|-------|
| Let's build GPT (Video 7) | Video | **PRIMARY** | Builds self-attention from scratch (single-head, multi-head, masked) |
| nn-zero-to-hero (repo) | GitHub | **PRIMARY** | Contains GPT notebook |
| Deep Dive into LLMs | Video | **PARTIAL** | Discusses Transformer internals conceptually |

### Ch05: Transformer

| Resource | Type | Coverage | Notes |
|----------|------|----------|-------|
| Let's build GPT (Video 7) | Video | **PRIMARY** | Full Transformer decoder: residual, layernorm, FFN, multi-head attention |
| Reproduce GPT-2 (Video 9) | Video | **PRIMARY** | Complete GPT-2 architecture in production-quality code |
| build-nanogpt (repo) | GitHub | **PRIMARY** | Step-by-step GPT-2 reproduction |
| nanoGPT (repo) | GitHub | **PRIMARY** | Clean GPT implementation |
| nanochat (repo) | GitHub | **STRONG** | Full Transformer training pipeline |
| nn-zero-to-hero (repo) | GitHub | **PRIMARY** | Contains GPT notebook |
| Deep Dive into LLMs | Video | **STRONG** | Conceptual walkthrough of Transformer |

### Ch06: Tokenization

| Resource | Type | Coverage | Notes |
|----------|------|----------|-------|
| GPT Tokenizer (Video 8) | Video | **PRIMARY** | Builds BPE tokenizer from scratch |
| minbpe (repo) | GitHub | **PRIMARY** | Clean BPE implementations (Basic, Regex, GPT-4) |
| nanochat (repo) | GitHub | **STRONG** | Tokenization as part of full pipeline |
| nn-zero-to-hero (repo) | GitHub | **PRIMARY** | Contains tokenizer notebook |
| Deep Dive into LLMs | Video | **PARTIAL** | Discusses tokenization in pretraining context |

### Ch07: Optimization

| Resource | Type | Coverage | Notes |
|----------|------|----------|-------|
| Makemore Part 3: Activations (Video 4) | Video | **PRIMARY** | Initialization, gradient flow, BatchNorm |
| Makemore Part 2: MLP (Video 3) | Video | **STRONG** | Learning rate, hyperparameters, overfitting |
| Reproduce GPT-2 (Video 9) | Video | **PRIMARY** | AdamW, LR scheduling, weight decay, grad accumulation |
| Building micrograd (Video 1) | Video | **STRONG** | Gradient descent fundamentals |
| A Recipe for Training Neural Nets | Blog | **PRIMARY** | Practical training methodology |
| build-nanogpt (repo) | GitHub | **PRIMARY** | Production optimization techniques |
| nanoGPT (repo) | GitHub | **STRONG** | Training loop with optimization |
| nanochat (repo) | GitHub | **STRONG** | Full training optimization |
| CS231n optimization notes | Course | **STRONG** | SGD, momentum, Adam theory |

### Ch08: Need for Speed I: Device (CPU/GPU)

| Resource | Type | Coverage | Notes |
|----------|------|----------|-------|
| Reproduce GPT-2 (Video 9) | Video | **PRIMARY** | GPU kernel optimization, flash attention, "nice numbers" |
| llm.c (repo) | GitHub | **PRIMARY** | Raw C/CUDA GPU programming |
| build-nanogpt (repo) | GitHub | **STRONG** | GPU optimization steps |
| nanoGPT (repo) | GitHub | **PARTIAL** | Basic GPU training |
| nanochat (repo) | GitHub | **STRONG** | GPU-optimized training pipeline |

### Ch09: Need for Speed II: Precision

| Resource | Type | Coverage | Notes |
|----------|------|----------|-------|
| Reproduce GPT-2 (Video 9) | Video | **PRIMARY** | TF32, BF16 mixed precision |
| llm.c (repo) | GitHub | **PRIMARY** | Low-level precision handling in C/CUDA |
| build-nanogpt (repo) | GitHub | **STRONG** | Mixed precision training steps |
| nanochat (repo) | GitHub | **STRONG** | Mixed precision in full pipeline |

### Ch10: Need for Speed III: Distributed

| Resource | Type | Coverage | Notes |
|----------|------|----------|-------|
| Reproduce GPT-2 (Video 9) | Video | **PRIMARY** | DDP implementation and usage |
| llm.c (repo) | GitHub | **STRONG** | Multi-GPU training in C/CUDA |
| build-nanogpt (repo) | GitHub | **STRONG** | DDP setup steps |
| nanochat (repo) | GitHub | **STRONG** | Distributed training support |

### Ch11: Datasets

| Resource | Type | Coverage | Notes |
|----------|------|----------|-------|
| Deep Dive into LLMs | Video | **STRONG** | Discusses pretraining data, data quality |
| Reproduce GPT-2 (Video 9) | Video | **PARTIAL** | FineWeb dataset usage, data loading |
| nanochat (repo) | GitHub | **STRONG** | Data loading, synthetic data, chat data |
| nanoGPT (repo) | GitHub | **PARTIAL** | Basic data preparation |

### Ch12: Inference I: kv-cache

| Resource | Type | Coverage | Notes |
|----------|------|----------|-------|
| llama2.c (repo) | GitHub | **STRONG** | Implements kv-cache in C inference |
| nanochat (repo) | GitHub | **STRONG** | Inference with kv-cache |
| Deep Dive into LLMs | Video | **PARTIAL** | Mentions inference optimization |

### Ch13: Inference II: Quantization

| Resource | Type | Coverage | Notes |
|----------|------|----------|-------|
| llama2.c (repo) | GitHub | **STRONG** | Supports quantized model inference |
| nanochat (repo) | GitHub | **PARTIAL** | Some quantization support |

### Ch14: Finetuning I: SFT

| Resource | Type | Coverage | Notes |
|----------|------|----------|-------|
| Deep Dive into LLMs | Video | **STRONG** | SFT conceptual walkthrough, conversation data |
| nanochat (repo) | GitHub | **PRIMARY** | Full SFT implementation, PEFT, chat finetuning |
| nanoGPT (repo) | GitHub | **PARTIAL** | Basic finetuning capability |

### Ch15: Finetuning II: RL/RLHF

| Resource | Type | Coverage | Notes |
|----------|------|----------|-------|
| Deep Dive into LLMs | Video | **STRONG** | RLHF, DeepSeek-R1, PPO concepts |
| nanochat (repo) | GitHub | **STRONG** | Optional RL on GSM8K |

### Ch16: Deployment

| Resource | Type | Coverage | Notes |
|----------|------|----------|-------|
| How I Use LLMs | Video | **STRONG** | Practical LLM usage, API ecosystem |
| llama2.c (repo) | GitHub | **STRONG** | Minimal inference deployment |
| nanochat (repo) | GitHub | **PRIMARY** | CLI + web UI serving, full deployment |

### Ch17: Multimodal

| Resource | Type | Coverage | Notes |
|----------|------|----------|-------|
| How I Use LLMs | Video | **PARTIAL** | Demos image/audio I/O, multimodal tools |
| Deep Dive into LLMs | Video | **PARTIAL** | Brief mention of multimodal capabilities |

---

## 8. Coverage Gap Analysis

### Coverage Heatmap

| Chapter | Karpathy Coverage | Rating | Notes |
|---------|-------------------|--------|-------|
| Ch01 Bigram | Multiple videos + repos | EXCELLENT | Fully covered by makemore Part 1 |
| Ch02 Micrograd | Dedicated video + repo | EXCELLENT | Fully covered by micrograd video + repo |
| Ch03 N-gram/MLP | Multiple videos + repo | EXCELLENT | Fully covered by makemore Parts 2-5 |
| Ch04 Attention | Dedicated video section | EXCELLENT | Fully covered by "Let's build GPT" |
| Ch05 Transformer | Multiple videos + repos | EXCELLENT | Best covered chapter overall |
| Ch06 Tokenization | Dedicated video + repo | EXCELLENT | Fully covered by Tokenizer video + minbpe |
| Ch07 Optimization | Multiple videos + blog | EXCELLENT | Well covered across many resources |
| Ch08 Device/GPU | Video + llm.c | GOOD | Reproduce GPT-2 video + llm.c cover this well |
| Ch09 Precision | Video + llm.c | GOOD | Covered in Reproduce GPT-2, but could go deeper on fp8 |
| Ch10 Distributed | Video + repos | GOOD | DDP covered; ZeRO less thoroughly |
| Ch11 Datasets | Partial in multiple | MODERATE | Discussed but no dedicated deep resource |
| Ch12 kv-cache | llama2.c + nanochat | MODERATE | Implemented in code but no dedicated video explanation |
| Ch13 Quantization | llama2.c | MODERATE | Implemented but not deeply explained |
| Ch14 SFT/LoRA | Deep Dive + nanochat | GOOD | nanochat covers SFT well; LoRA/PEFT less deeply |
| Ch15 RL/RLHF | Deep Dive + nanochat | MODERATE | Conceptually covered; hands-on RL is limited |
| Ch16 Deployment | nanochat + How I Use LLMs | GOOD | nanochat has full web UI; "How I Use LLMs" gives ecosystem view |
| Ch17 Multimodal | Minimal | WEAK | Only tangentially mentioned; VQVAE/diffusion not covered |

### Tier 1: Excellent Coverage (Minimal Supplementation Needed)

These chapters are thoroughly covered by existing Karpathy resources. Our project can closely follow his materials:

- **Ch01 Bigram** -- Makemore Part 1 is a near-perfect match
- **Ch02 Micrograd** -- Micrograd video + repo is the definitive resource
- **Ch03 N-gram/MLP** -- Makemore Parts 2-5 cover this deeply
- **Ch04 Attention** -- "Let's build GPT" covers self-attention from scratch
- **Ch05 Transformer** -- The single most covered topic across all resources
- **Ch06 Tokenization** -- GPT Tokenizer video + minbpe is comprehensive
- **Ch07 Optimization** -- Covered across multiple videos + "Recipe" blog post

### Tier 2: Good Coverage (Some Supplementation Needed)

These chapters are covered but may need additional depth or dedicated exercises:

- **Ch08 Device/GPU** -- Covered in "Reproduce GPT-2" and llm.c, but students may need more structured introduction to GPU computing concepts
- **Ch09 Precision** -- Mixed precision covered in the video, but fp8 and deeper numerical analysis may need external resources
- **Ch10 Distributed** -- DDP is shown, but ZeRO, FSDP, and tensor parallelism need supplementation
- **Ch14 SFT/LoRA** -- SFT is well-covered via nanochat and "Deep Dive"; LoRA/PEFT mechanics need dedicated supplementation
- **Ch16 Deployment** -- nanochat provides a full stack, but API design, scaling, and production deployment patterns need more

### Tier 3: Moderate Coverage (Significant Supplementation Needed)

These chapters have some coverage but lack dedicated Karpathy resources:

- **Ch11 Datasets** -- Data quality is discussed in "Deep Dive" and data loading in nanochat, but there is no dedicated treatment of dataset curation, data mixing, deduplication, synthetic data generation, or data pipeline engineering
- **Ch12 kv-cache** -- Implemented in llama2.c and nanochat code but never explained in a dedicated video/blog. Students need a walkthrough of *why* and *how* kv-cache works
- **Ch13 Quantization** -- Present in llama2.c but not deeply explained. PTQ, QAT, GPTQ, AWQ, and practical quantization techniques need external coverage
- **Ch15 RL/RLHF** -- "Deep Dive" provides conceptual coverage and nanochat has optional RL, but PPO, DPO, reward modeling, and RLHF pipelines are not built from scratch in any Karpathy resource

### Tier 4: Weak Coverage (Major Supplementation Needed)

- **Ch17 Multimodal** -- This is the biggest gap. Karpathy mentions multimodal capabilities in "How I Use LLMs" from a user perspective, but VQVAE, diffusion transformers, vision encoders, and multimodal architectures have no dedicated Karpathy resource. This chapter will require the most original content and external references.

### Supplementation Priority

Based on the gap analysis, our project should prioritize creating original content for these chapters (ordered by gap severity):

1. **Ch17 Multimodal** -- Needs entirely new content (VQVAE, diffusion transformer)
2. **Ch13 Quantization** -- Needs dedicated explainer (PTQ, QAT, GPTQ, AWQ)
3. **Ch12 kv-cache** -- Needs dedicated visual walkthrough
4. **Ch15 RL/RLHF** -- Needs hands-on implementation (PPO, DPO, reward model)
5. **Ch11 Datasets** -- Needs dedicated data engineering content
6. **Ch10 Distributed** -- Needs ZeRO/FSDP/tensor parallelism depth
7. **Ch14 SFT/LoRA** -- Needs LoRA mechanics walkthrough
8. **Ch09 Precision** -- Needs fp8 and deeper numerical coverage

---

## Appendix: Resource Quick-Reference by Type

### All YouTube Videos (Chronological)
1. Building micrograd (Aug 2022) -- https://youtu.be/VMj-3S1tku0
2. Makemore Part 1: Bigrams (Sep 2022) -- https://youtu.be/PaCmpygFfXo
3. Makemore Part 2: MLP (Oct 2022) -- https://youtu.be/TCH_1BHY58I
4. Makemore Part 3: Activations & BatchNorm (Nov 2022) -- https://youtu.be/P6sfmUTpUmc
5. Makemore Part 4: Backprop Ninja (Dec 2022) -- https://youtu.be/q8SA3rM6ckI
6. Makemore Part 5: WaveNet (Jan 2023) -- https://youtu.be/t3YJ5hKiMQ0
7. Let's build GPT (Jan 2023) -- https://youtube.com/watch?v=kCc8FmEb1nY
8. Intro to LLMs (Nov 2023) -- https://youtube.com/watch?v=zjkBMFhNj_g
9. GPT Tokenizer (Feb 2024) -- https://youtu.be/zduSFxRajkE
10. Reproduce GPT-2 (Jun 2024) -- https://youtube.com/watch?v=l8pRSuU81PU
11. Deep Dive into LLMs (Feb 2025) -- https://youtube.com/watch?v=7xTGNNLPyMI
12. How I Use LLMs (Feb 2025) -- https://youtube.com/watch?v=EWvNQjAaOHw

### All GitHub Repositories
- https://github.com/karpathy/micrograd
- https://github.com/karpathy/makemore
- https://github.com/karpathy/nn-zero-to-hero
- https://github.com/karpathy/minbpe
- https://github.com/karpathy/build-nanogpt
- https://github.com/karpathy/nanoGPT
- https://github.com/karpathy/llm.c
- https://github.com/karpathy/llama2.c
- https://github.com/karpathy/nanochat
- https://github.com/karpathy/LLM101n

### All Blog Posts
- https://karpathy.github.io/2015/05/21/rnn-effectiveness/
- https://karpathy.github.io/2019/04/25/recipe/
- https://karpathy.github.io/neuralnets/
- https://karpathy.medium.com/software-2-0-a64152b37c35

### Course Materials
- https://cs231n.stanford.edu/
- https://cs231n.github.io/
