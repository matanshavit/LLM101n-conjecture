# LLM101n: Let's build a Storyteller (Community Edition)

> Built by [Claude Code](https://claude.ai/claude-code) (Opus 4.6) with human guidance and curation.

Based on Andrej Karpathy's [LLM101n course outline](https://github.com/karpathy/LLM101n), this project is a self-guided version of the course using publicly available materials.

> What I cannot create, I do not understand. -Richard Feynman

Build a Storyteller AI Large Language Model (LLM) end-to-end from basics to a functioning web app, from scratch in Python, C and CUDA.

## Getting Started

Start with **[CURRICULUM.md](CURRICULUM.md)** — a structured learning path through all 17 chapters with objectives, hands-on tasks, checkpoints, and resources.

## Project Structure

- `CURRICULUM.md` — The learning roadmap: what to do, in what order, and how to verify you've learned it
- `research/` — 12 research documents covering all 17 chapters, used to build the curriculum. These contain deeper detail than the curriculum and serve as reference material.

## Original Syllabus (17 Chapters)

- Chapter 01 **Bigram Language Model** (language modeling)
- Chapter 02 **Micrograd** (machine learning, backpropagation)
- Chapter 03 **N-gram model** (multi-layer perceptron, matmul, gelu)
- Chapter 04 **Attention** (attention, softmax, positional encoder)
- Chapter 05 **Transformer** (transformer, residual, layernorm, GPT-2)
- Chapter 06 **Tokenization** (minBPE, byte pair encoding)
- Chapter 07 **Optimization** (initialization, optimization, AdamW)
- Chapter 08 **Need for Speed I: Device** (device, CPU, GPU, ...)
- Chapter 09 **Need for Speed II: Precision** (mixed precision training, fp16, bf16, fp8, ...)
- Chapter 10 **Need for Speed III: Distributed** (distributed optimization, DDP, ZeRO)
- Chapter 11 **Datasets** (datasets, data loading, synthetic data generation)
- Chapter 12 **Inference I: kv-cache** (kv-cache)
- Chapter 13 **Inference II: Quantization** (quantization)
- Chapter 14 **Finetuning I: SFT** (supervised finetuning SFT, PEFT, LoRA, chat)
- Chapter 15 **Finetuning II: RL** (reinforcement learning, RLHF, PPO, DPO)
- Chapter 16 **Deployment** (API, web app)
- Chapter 17 **Multimodal** (VQVAE, diffusion transformer)

## How This Was Made

This project was created using [Claude Code](https://claude.ai/claude-code) running Anthropic's Opus 4.6 model, with human direction and review.

**The process:**
1. **Research phase** — Claude Code systematically researched each of the 17 chapters, gathering publicly available resources (Karpathy's videos, lectures, blog posts, papers, and open-source code). This produced 12 research documents covering all topics.
2. **Curriculum synthesis** — The research was distilled into a single structured curriculum (`CURRICULUM.md`) with learning objectives, hands-on tasks, verification checkpoints, and supplementary resources for each chapter.

All content was reviewed and curated by a human collaborator.

## License

This project is licensed under the MIT License — see [LICENSE](LICENSE) for details.
