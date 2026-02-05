# Chapter 14-15: Finetuning -- SFT and Reinforcement Learning

> Covers LLM101n Chapters 14 (Finetuning I: SFT) and 15 (Finetuning II: RL).
> Topics: supervised finetuning, LoRA, QLoRA, PEFT, chat templates, instruction datasets, RLHF, PPO, DPO, Constitutional AI, InstructGPT.

---

## Table of Contents

1. [Chapter 14: Supervised Fine-Tuning (SFT)](#chapter-14-supervised-fine-tuning-sft)
   - [The Pre-training to Fine-tuning Paradigm](#the-pre-training-to-fine-tuning-paradigm)
   - [What SFT Actually Does](#what-sft-actually-does)
   - [Base vs Chat vs Instruct Models](#base-vs-chat-vs-instruct-models)
   - [Full Fine-Tuning](#full-fine-tuning)
   - [Parameter-Efficient Fine-Tuning (PEFT)](#parameter-efficient-fine-tuning-peft)
   - [LoRA: Low-Rank Adaptation](#lora-low-rank-adaptation)
   - [QLoRA: Quantized LoRA](#qlora-quantized-lora)
   - [Other PEFT Methods](#other-peft-methods)
   - [Chat Formatting and Templates](#chat-formatting-and-templates)
   - [Instruction Datasets](#instruction-datasets)
2. [Chapter 15: Reinforcement Learning from Human Feedback](#chapter-15-reinforcement-learning-from-human-feedback)
   - [Why SFT Is Not Enough: The Alignment Problem](#why-sft-is-not-enough-the-alignment-problem)
   - [The RLHF Pipeline](#the-rlhf-pipeline)
   - [Reward Modeling](#reward-modeling)
   - [PPO: Proximal Policy Optimization](#ppo-proximal-policy-optimization)
   - [KL Divergence Penalty](#kl-divergence-penalty)
   - [DPO: Direct Preference Optimization](#dpo-direct-preference-optimization)
   - [Constitutional AI](#constitutional-ai)
   - [The InstructGPT Blueprint](#the-instructgpt-blueprint)
3. [Implementation Guide](#implementation-guide)
   - [HuggingFace TRL: SFTTrainer](#huggingface-trl-sfttrainer)
   - [HuggingFace TRL: DPOTrainer](#huggingface-trl-dpotrainer)
   - [LoRA Configuration with PEFT](#lora-configuration-with-peft)
   - [Axolotl Framework](#axolotl-framework)
   - [Unsloth](#unsloth)
4. [Practical Considerations](#practical-considerations)
   - [Hardware Requirements](#hardware-requirements)
   - [Hyperparameter Recommendations](#hyperparameter-recommendations)
   - [Evaluation: MT-Bench and AlpacaEval](#evaluation-mt-bench-and-alpacaeval)
5. [Key Papers and Resources](#key-papers-and-resources)

---

## Chapter 14: Supervised Fine-Tuning (SFT)

### The Pre-training to Fine-tuning Paradigm

Modern LLM development follows a multi-stage pipeline:

1. **Pre-training**: Train a large model on massive unlabeled text corpora (books, web pages, code) using next-token prediction. This produces a *base model* -- a powerful text completion engine that has learned language, facts, and reasoning patterns, but has no concept of following instructions or being helpful.

2. **Supervised Fine-Tuning (SFT)**: Take the pre-trained base model and further train it on curated (instruction, response) pairs. This teaches the model to follow instructions, answer questions, engage in dialogue, and behave like an assistant rather than an autocomplete engine.

3. **Alignment / RL (covered in Chapter 15)**: Further refine the SFT model using human preference data and reinforcement learning to improve helpfulness, reduce harmful outputs, and align behavior with human values.

The key insight is that pre-training gives the model *knowledge and capability*, while fine-tuning gives it *behavior and format*. A surprisingly small amount of high-quality fine-tuning data (thousands to tens of thousands of examples) can dramatically change how the model behaves, because the underlying capabilities were already learned during pre-training.

This is sometimes called the "superficial alignment hypothesis" -- SFT primarily teaches the model the *style and format* of a helpful assistant, not new knowledge. The LIMA paper (Zhou et al., 2023) demonstrated that fine-tuning LLaMA-65B on just 1,000 carefully curated examples produced a model competitive with GPT-4 in some evaluations.

- LIMA paper: https://arxiv.org/abs/2305.11206

### What SFT Actually Does

In supervised fine-tuning, the training objective is identical to pre-training: next-token prediction (cross-entropy loss). The difference is the data format. Instead of raw text, the model is trained on structured (instruction, response) pairs, typically formatted with special tokens.

During SFT, the loss is usually computed only on the *response tokens* (not the instruction/prompt tokens). This is called "completion-only" or "response masking" training. The model sees the instruction as context but is only trained to predict the response. This prevents the model from learning to generate instructions and focuses training on producing high-quality responses.

```
Instruction: "Explain photosynthesis in simple terms."
Response: "Photosynthesis is the process by which plants convert sunlight..."
         ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
         Loss computed only on these tokens
```

### Base vs Chat vs Instruct Models

Understanding the naming conventions used by model providers:

| Model Type | Training Stage | Behavior | Example |
|---|---|---|---|
| **Base** | Pre-training only | Text completion; continues any prompt | `Llama-3-8B`, `Mistral-7B-v0.1` |
| **Instruct** | Pre-training + SFT | Follows single-turn instructions | `Mistral-7B-Instruct-v0.1` |
| **Chat** | Pre-training + SFT + RLHF | Multi-turn conversation, aligned | `Llama-3-8B-Chat`, `GPT-4` |

A base model prompted with "What is the capital of France?" might complete it as "What is the capital of Germany? What is the capital of Spain?..." because it has learned to predict text that looks like the training data (which contains many lists of questions). An instruct/chat model would respond with "The capital of France is Paris."

The distinction between "instruct" and "chat" is not always rigorous -- different providers use the terms differently. The important distinction is between *base* (pre-trained only) and *fine-tuned* (SFT and/or RLHF applied).

### Full Fine-Tuning

Full fine-tuning updates *all* parameters of the pre-trained model during training. This is the most straightforward approach and generally achieves the best performance, but has significant practical drawbacks:

**Advantages:**
- Maximum expressiveness -- every parameter can adapt
- No architectural changes or compromises
- Well-understood training dynamics

**Disadvantages:**
- Enormous memory requirements: a 7B parameter model in FP16 requires approximately 14 GB just for weights, plus roughly 3x more for optimizer states and gradients (Adam stores two momentum buffers per parameter), totaling approximately 100-120 GB of VRAM
- Full fine-tuning of a 70B model requires multiple A100-80GB GPUs
- Need to store a complete copy of the model for each fine-tuned variant
- Risk of catastrophic forgetting -- the model may lose pre-trained capabilities

**Rule of thumb for full fine-tuning memory**: approximately 16 GB of VRAM per billion parameters (weights + gradients + optimizer states in mixed precision).

### Parameter-Efficient Fine-Tuning (PEFT)

PEFT methods address the impracticality of full fine-tuning by updating only a small subset of parameters while keeping most of the pre-trained model frozen. The core idea: instead of modifying 7 billion parameters, modify a few million and get 90-100% of the performance.

Key PEFT approaches:

| Method | Mechanism | Trainable Params | Inference Overhead |
|---|---|---|---|
| **LoRA** | Low-rank weight updates via decomposed matrices | 0.1-1% | None (weights merge) |
| **QLoRA** | LoRA on 4-bit quantized model | 0.1-1% | Minimal |
| **Prefix Tuning** | Learnable prefix tokens prepended to layers | < 0.1% | Slight |
| **Prompt Tuning** | Learnable soft prompt embeddings | < 0.01% | Slight |
| **Adapters** | Small bottleneck layers inserted into transformer blocks | 1-5% | Slight |
| **IA3** | Learned rescaling of activations | < 0.01% | None |

LoRA and QLoRA have become the dominant methods due to their strong performance, simplicity, and zero inference overhead (LoRA weights can be merged into the base model after training).

HuggingFace PEFT library: https://huggingface.co/docs/peft/en/index
GitHub: https://github.com/huggingface/peft

### LoRA: Low-Rank Adaptation

LoRA is the most widely used PEFT method. The core insight is that the weight updates during fine-tuning have low intrinsic rank -- you do not need to update all dimensions of the weight matrices to adapt the model effectively.

**How LoRA works:**

For a pre-trained weight matrix `W` of dimensions `d x k`, instead of computing a full update `delta_W` (also `d x k`), LoRA decomposes the update into two low-rank matrices:

```
delta_W = B * A

where:
  A has shape (r x k)  -- "down projection"
  B has shape (d x r)  -- "up projection"
  r << min(d, k)       -- the rank (typically 8, 16, 32, 64)
```

The forward pass becomes:

```
h = W*x + (B * A)*x * (alpha / r)
```

Where `alpha` is a scaling hyperparameter.

**Key properties:**
- A is initialized with random Gaussian values; B is initialized to zero. This means `delta_W = 0` at the start of training, so the model begins identical to the pre-trained model.
- After training, `B * A` can be computed once and added to `W`, resulting in zero additional inference cost.
- Different LoRA adapters can be swapped in and out of the same base model, enabling multi-task serving.
- Parameter reduction: for a 4096 x 4096 weight matrix with rank 16, LoRA requires `4096*16 + 16*4096 = 131,072` parameters instead of `16,777,216` -- a 128x reduction.

**Which layers to apply LoRA to:**

The original paper applied LoRA only to the query and value projection matrices (`W_q`, `W_v`) in attention. However, subsequent research (including Sebastian Raschka's experiments) has shown that applying LoRA to *all* linear layers -- including `W_k`, `W_o`, and the MLP layers (`W_up`, `W_down`, `W_gate`) -- consistently improves performance. This is now the recommended practice.

**LoRA paper:** Hu et al., "LoRA: Low-Rank Adaptation of Large Language Models" (2021)
https://arxiv.org/abs/2106.09685
GitHub: https://github.com/microsoft/LoRA

### QLoRA: Quantized LoRA

QLoRA combines LoRA with aggressive quantization of the base model, enabling fine-tuning on dramatically less hardware:

1. **4-bit NormalFloat (NF4) quantization**: The base model weights are quantized to 4-bit using a quantization scheme specifically designed for normally distributed neural network weights.
2. **Double quantization**: The quantization constants themselves are quantized, saving additional memory.
3. **Paged optimizers**: Uses NVIDIA unified memory to handle memory spikes via CPU offloading.
4. **LoRA adapters**: Trainable LoRA parameters remain in BFloat16/Float16 precision.

Gradients flow through the frozen 4-bit quantized base model into the LoRA adapters during backpropagation. Despite the aggressive quantization of the base weights, the LoRA adapters train in full precision, and the final performance matches 16-bit full fine-tuning.

**Impact on hardware requirements:**

| Model Size | Full FT (FP16) | LoRA (FP16) | QLoRA (NF4) |
|---|---|---|---|
| 7B | ~100 GB | ~18 GB | ~6-10 GB |
| 13B | ~200 GB | ~35 GB | ~12-16 GB |
| 70B | ~1,100 GB | ~160 GB | ~40-48 GB |

QLoRA made it possible to fine-tune a 65B parameter model on a single 48 GB GPU -- a task that would have been impossible without it.

**QLoRA paper:** Dettmers et al., "QLoRA: Efficient Finetuning of Quantized LLMs" (2023)
https://arxiv.org/abs/2305.14314

### Other PEFT Methods

**Prefix Tuning** (Li & Liang, 2021): Prepends learnable continuous vectors ("virtual tokens") to the keys and values in each attention layer. The model learns to attend to these prefixes to adapt its behavior. Does not modify any original weights.
- Paper: https://arxiv.org/abs/2101.00190

**Prompt Tuning** (Lester et al., 2021): A simplified version of prefix tuning that prepends learnable embeddings only to the input layer. As model scale increases, prompt tuning approaches the performance of full fine-tuning.
- Paper: https://arxiv.org/abs/2104.08691

**Adapters** (Houlsby et al., 2019): Inserts small bottleneck layers (down-project, nonlinearity, up-project) between existing transformer sub-layers. Effective but adds inference latency since the adapter layers cannot be merged.
- Paper: https://arxiv.org/abs/1902.00751

**IA3** (Liu et al., 2022): Learns three rescaling vectors that multiply the keys, values, and intermediate activations. Extremely parameter-efficient but less expressive than LoRA.
- Paper: https://arxiv.org/abs/2205.05638

In practice, LoRA and QLoRA dominate due to their balance of performance, simplicity, and zero inference overhead.

### Chat Formatting and Templates

When fine-tuning a model for conversation, the training data must be formatted with special tokens that delineate roles (system, user, assistant) and turn boundaries. The model learns to generate text in the assistant role, conditioned on the conversation history.

**ChatML format** (used by Qwen, SmolLM, and others):
```
<|im_start|>system
You are a helpful assistant.<|im_end|>
<|im_start|>user
What is the capital of France?<|im_end|>
<|im_start|>assistant
The capital of France is Paris.<|im_end|>
```

**Llama 3 format**:
```
<|begin_of_text|><|start_header_id|>system<|end_header_id|>

You are a helpful assistant.<|eot_id|><|start_header_id|>user<|end_header_id|>

What is the capital of France?<|eot_id|><|start_header_id|>assistant<|end_header_id|>

The capital of France is Paris.<|eot_id|>
```

**Mistral format**:
```
<s>[INST] What is the capital of France? [/INST] The capital of France is Paris.</s>
```

**Why templates matter:**
- Each model family is trained with a specific template. Using the wrong template at inference time degrades performance severely.
- The HuggingFace `transformers` library stores the template in the tokenizer's `chat_template` field (a Jinja2 template string) and provides `tokenizer.apply_chat_template()` to format conversations automatically.
- When fine-tuning, the TRL `SFTTrainer` automatically applies the model's chat template to conversational datasets.

HuggingFace chat templates documentation: https://huggingface.co/docs/transformers/main/en/chat_templating
Chat templates reference: https://github.com/chujiezheng/chat_templates

### Instruction Datasets

The quality and format of fine-tuning data are critical. Several landmark instruction datasets:

**Stanford Alpaca** (2023):
- 52,000 instruction-following examples generated by prompting OpenAI's `text-davinci-003` using the self-instruct method
- Started with 175 human-written seed examples, then used the model to generate more
- Cost less than $500 to create
- Format: `{"instruction": "...", "input": "...", "output": "..."}`
- Demonstrated that a relatively small amount of instruction data could produce a capable assistant
- GitHub: https://github.com/tatsu-lab/stanford_alpaca
- HuggingFace: https://huggingface.co/datasets/tatsu-lab/alpaca
- Blog post: https://crfm.stanford.edu/2023/03/13/alpaca.html

**ShareGPT**:
- Conversations shared by real ChatGPT users via the ShareGPT platform
- Multi-turn, diverse real-world instructions
- Used to train Vicuna, one of the earliest strong open-source chat models
- Higher quality and diversity than synthetic datasets because the instructions reflect genuine user needs
- Various cleaned versions available on HuggingFace

**OpenAssistant Conversations (OASST)** (2023):
- OASST1: 161,443 messages across 66,497 conversation trees in 35 languages, created by 13,500 volunteers
- OASST2: 128,575 training samples (expanded version through November 2023)
- Human-generated and human-annotated with quality ratings
- Multi-turn conversation trees with branching responses ranked by quality
- HuggingFace: https://huggingface.co/datasets/OpenAssistant/oasst1
- OASST2: https://huggingface.co/datasets/OpenAssistant/oasst2

**Other notable datasets:**
- **Dolly** (Databricks): 15,000 human-written instruction-response pairs, commercially licensed (CC BY-SA 3.0). https://huggingface.co/datasets/databricks/databricks-dolly-15k
- **FLAN Collection** (Google): Massive multi-task instruction dataset spanning 1,800+ tasks. https://github.com/google-research/FLAN
- **UltraChat** (Tsinghua): 1.5M multi-turn dialogues generated by GPT models, used to train Zephyr. https://huggingface.co/datasets/stingning/ultrachat
- **Open Hermes 2.5**: 1M+ examples from diverse sources, curated by Teknium. https://huggingface.co/datasets/teknium/OpenHermes-2.5

**Data quality principles:**
- Quality over quantity: 1,000 excellent examples can outperform 100,000 mediocre ones (LIMA result)
- Diversity of instructions matters more than volume
- Multi-turn conversations teach the model to maintain context
- Response length and style in training data directly shape model behavior

---

## Chapter 15: Reinforcement Learning from Human Feedback

### Why SFT Is Not Enough: The Alignment Problem

SFT teaches a model *how* to respond to instructions, but it does not teach the model *what constitutes a good response*. Several problems persist after SFT alone:

1. **Hallucination**: SFT models confidently generate plausible-sounding but factually incorrect information. The training objective (predict the next token given context) does not penalize incorrectness.

2. **Harmful content**: The model may comply with requests to generate harmful, biased, or dangerous content. SFT on demonstrations of helpful behavior does not teach refusal.

3. **Sycophancy**: Models tend to agree with the user rather than provide honest, accurate responses.

4. **Verbosity and hedging**: SFT models often produce unnecessarily long responses or refuse to take clear positions.

5. **Misalignment between loss and quality**: Cross-entropy loss treats all token errors equally -- getting one word wrong in a factual claim is penalized the same as an irrelevant stylistic variation. But humans perceive quality differently; a factual error is far worse than a word choice difference.

The fundamental issue is that the SFT objective (next-token prediction on demonstrations) is a *proxy* for what we actually want (helpful, harmless, honest responses). Reinforcement learning from human feedback (RLHF) directly optimizes for human preferences, closing this gap.

### The RLHF Pipeline

The standard RLHF pipeline, as established by InstructGPT (Ouyang et al., 2022), has three stages:

**Stage 1: Supervised Fine-Tuning (SFT)**
Train a base model on high-quality (prompt, response) demonstrations. This creates the starting point for RL -- a model that can follow instructions but is not yet aligned.

**Stage 2: Reward Model Training**
- Collect comparison data: given a prompt, generate multiple responses from the SFT model, and have human annotators rank them from best to worst
- Train a reward model (RM) to predict human preferences: given a (prompt, response) pair, output a scalar reward score
- The RM is typically initialized from the SFT model (same architecture, but the final unembedding layer is replaced with a scalar head)
- Trained with the Bradley-Terry ranking loss on preference pairs

**Stage 3: RL Optimization with PPO**
- Use the reward model as a scoring function
- Optimize the SFT model (now called the "policy") to maximize reward using PPO
- Add a KL divergence penalty to prevent the policy from diverging too far from the SFT model (the "reference model")
- The optimization objective is:

```
maximize  E[R(prompt, response)] - beta * KL(policy || reference)
```

Where `R` is the reward model score, `beta` controls the strength of the KL penalty, and the expectation is over prompts from the dataset and responses sampled from the current policy.

### Reward Modeling

The reward model is the bridge between human preferences and the RL optimization. It learns to score (prompt, response) pairs in a way that agrees with human rankings.

**Training data**: Pairs of responses (y_w, y_l) where y_w is preferred over y_l by human annotators. Given a prompt x:

```
Loss = -log(sigmoid(r(x, y_w) - r(x, y_l)))
```

This is the Bradley-Terry model loss: it pushes the reward of the preferred response higher than the dispreferred one.

**Practical considerations:**
- InstructGPT used 33,000 comparisons from a team of 40 human labelers
- Inter-annotator agreement is typically 70-80%, reflecting the inherent subjectivity of preferences
- Reward models are imperfect proxies -- they can be "hacked" by the RL policy finding outputs that score high on the RM but are actually low quality (reward hacking/over-optimization)
- Larger reward models tend to be more robust to reward hacking
- Ensemble or committee-based reward models can improve reliability

### PPO: Proximal Policy Optimization

PPO is the RL algorithm used in the RLHF pipeline to optimize the policy (language model) against the reward model. Originally developed by Schulman et al. (2017) for game playing and robotics, it was adapted for language model alignment.

**Why PPO for LLMs:**
- Stable training -- avoids the large, destructive policy updates that can occur with vanilla policy gradient methods
- Sample efficient relative to other policy gradient methods
- Well-studied and understood

**How PPO works (simplified for the LLM setting):**

1. **Sample**: Generate responses from the current policy for a batch of prompts
2. **Score**: Compute rewards using the reward model and the KL penalty
3. **Estimate advantages**: Use a value function (critic) to estimate which tokens contributed positively or negatively to the reward
4. **Update**: Compute the policy gradient, but *clip* the update to prevent any single step from changing the policy too much:

```
L_clip = min(r_t * A_t, clip(r_t, 1-epsilon, 1+epsilon) * A_t)
```

Where `r_t` is the probability ratio (new policy / old policy) and `A_t` is the advantage estimate.

**Architecture in the LLM RLHF setting:**
The system requires four models in memory simultaneously:
1. The **policy model** (being trained)
2. The **reference model** (frozen copy of the SFT model, for KL computation)
3. The **reward model** (frozen, provides scores)
4. The **value model / critic** (estimates expected future reward, trained alongside the policy)

This 4-model requirement makes PPO-based RLHF extremely memory intensive.

**PPO paper:** Schulman et al., "Proximal Policy Optimization Algorithms" (2017)
https://arxiv.org/abs/1707.06347

### KL Divergence Penalty

The KL divergence penalty is essential for preventing the policy from collapsing during RL optimization.

**Why it is necessary:**
Without the KL penalty, the policy would rapidly find degenerate outputs that exploit quirks in the reward model (reward hacking). For example, the model might learn to always output a specific phrase that happens to score high with the RM, regardless of the prompt. The KL penalty keeps the policy close to the SFT model, preserving its general capabilities.

**How it works:**
For each generated token, compute the log probability under both the current policy and the reference (SFT) model. The KL divergence is:

```
KL(policy || reference) = E[log(policy(token|context)) - log(reference(token|context))]
```

The final reward for each response is:

```
reward_final = reward_model_score - beta * KL_per_token
```

Where `beta` is a crucial hyperparameter:
- Too small: policy diverges, reward hacking occurs
- Too large: policy cannot improve beyond the SFT model
- Typical values: 0.01 to 0.2, often adapted dynamically during training

### DPO: Direct Preference Optimization

DPO is a simpler alternative to the PPO-based RLHF pipeline that has become increasingly popular. The key insight is that the optimal policy under the RLHF objective (maximize reward minus KL penalty) has a closed-form relationship with the reward function. This means you can skip reward model training and PPO entirely, and instead directly optimize the policy on preference data.

**The DPO loss:**

```
L_DPO = -log sigmoid(beta * (log(pi(y_w|x)/pi_ref(y_w|x)) - log(pi(y_l|x)/pi_ref(y_l|x))))
```

Where:
- `pi` is the policy being trained
- `pi_ref` is the reference (SFT) model
- `y_w` is the preferred response
- `y_l` is the dispreferred response
- `beta` controls the deviation from the reference model

**Intuition**: DPO increases the log probability of preferred responses and decreases the log probability of dispreferred responses, but it is *relative* -- what matters is the margin between them, normalized by the reference model. This prevents the model from simply learning to output longer text or common phrases.

**Advantages of DPO over PPO:**
- Much simpler to implement (a standard supervised learning loop)
- Only requires 2 models in memory (policy + reference), not 4
- No reward model training or RL infrastructure needed
- More stable training (no value function estimation, no clipping)
- Typically faster to converge

**Disadvantages of DPO vs PPO:**
- Less flexible: cannot easily incorporate reward signals beyond pairwise preferences
- May be less effective when the preference data does not closely match the policy's distribution (off-policy issue)
- The policy implicitly defines a reward function, which cannot be inspected or reused separately

**DPO paper:** Rafailov et al., "Direct Preference Optimization: Your Language Model is Secretly a Reward Model" (2023)
https://arxiv.org/abs/2305.18290

**Recent variants:**
- **IPO** (Identity Preference Optimization): avoids overfitting to preference data. https://arxiv.org/abs/2310.12036
- **KTO** (Kahneman-Tversky Optimization): works with binary (good/bad) feedback rather than paired preferences. https://arxiv.org/abs/2402.01306
- **ORPO** (Odds Ratio Preference Optimization): combines SFT and preference alignment in a single stage. https://arxiv.org/abs/2403.07691
- **SimPO** (Simple Preference Optimization): reference-model-free DPO variant. https://arxiv.org/abs/2405.14734
- **GRPO** (Group Relative Policy Optimization): used by DeepSeek, groups responses and uses relative ranking within the group. https://arxiv.org/abs/2402.03300

### Constitutional AI

Constitutional AI (CAI), introduced by Anthropic (Bai et al., 2022), replaces human feedback with AI feedback guided by a set of principles (a "constitution"). This addresses the scalability and cost limitations of human annotation.

**The CAI process:**

**Stage 1 -- Supervised (Self-Critique and Revision):**
1. Generate a response to a potentially harmful prompt
2. Ask the model to critique its own response based on a constitutional principle (e.g., "Is this response harmful?")
3. Ask the model to revise its response based on the critique
4. Fine-tune on the revised responses

**Stage 2 -- RL from AI Feedback (RLAIF):**
1. For each prompt, generate multiple responses
2. Use the AI model itself to judge which response better adheres to the constitutional principles
3. Train a preference model on these AI-generated comparisons
4. Run RL (PPO) using this preference model

**Key constitutional principles** (examples from the paper):
- "Choose the response that is the most helpful, honest, and harmless"
- "Choose the response that is least likely to be perceived as harmful or toxic"
- "Choose the response that sounds most similar to what a peaceful, ethical, wise person would say"

**Why it matters:**
- Dramatically reduces dependence on human annotators
- The constitution can be explicitly stated and modified, making the alignment process more transparent
- Scales better than human annotation
- Can address subtle safety issues that are hard to specify in training examples

**Constitutional AI paper:** Bai et al., "Constitutional AI: Harmlessness from AI Feedback" (2022)
https://arxiv.org/abs/2212.08073

### The InstructGPT Blueprint

InstructGPT (Ouyang et al., 2022) is the foundational work that established the three-stage pipeline now used (with variations) by virtually all frontier LLM developers. It turned GPT-3 from a text completion engine into a helpful assistant.

**The three stages:**

1. **SFT on demonstrations**: Collected 13,000 (prompt, ideal_response) pairs from human contractors. Fine-tuned GPT-3 (1.3B, 6B, and 175B versions) on this data.

2. **Reward model training**: Collected 33,000 comparisons (prompt + 4-9 ranked responses per prompt). Trained a 6B parameter reward model to predict which response humans preferred.

3. **PPO optimization**: Used the reward model to optimize the SFT model with PPO + KL penalty. The KL penalty prevented the model from diverging too far from the SFT checkpoint.

**Key findings:**
- A 1.3B InstructGPT model was preferred over the 175B GPT-3 base model by human evaluators -- alignment matters more than scale
- RLHF reduced harmful outputs, improved truthfulness, and produced more helpful responses
- The model still hallucinated and could be jailbroken, but the alignment was a significant improvement
- Only 40 human contractors were needed for the labeling work

**InstructGPT paper:** Ouyang et al., "Training language models to follow instructions with human feedback" (2022)
https://arxiv.org/abs/2203.02155

---

## Implementation Guide

### HuggingFace TRL: SFTTrainer

The TRL (Transformer Reinforcement Learning) library provides high-level trainers for every stage of the post-training pipeline.

Documentation: https://huggingface.co/docs/trl/en/index
GitHub: https://github.com/huggingface/trl

**Basic SFT example:**

```python
from datasets import load_dataset
from trl import SFTConfig, SFTTrainer

# Load a conversational dataset
dataset = load_dataset("HuggingFaceH4/ultrachat_200k", split="train_sft")

# Configure training
sft_config = SFTConfig(
    output_dir="./sft_output",
    # Training hyperparameters
    num_train_epochs=1,
    per_device_train_batch_size=4,
    gradient_accumulation_steps=4,
    learning_rate=2e-5,
    lr_scheduler_type="cosine",
    warmup_ratio=0.1,
    bf16=True,
    # Sequence length
    max_seq_length=2048,
    # Logging
    logging_steps=10,
    save_strategy="epoch",
)

trainer = SFTTrainer(
    model="meta-llama/Llama-3-8B",
    args=sft_config,
    train_dataset=dataset,
)

trainer.train()
```

**Key SFTTrainer features:**
- Automatically applies the model's chat template to conversational datasets
- Supports packing (concatenating multiple short examples into one sequence for efficiency)
- Integrates with PEFT for LoRA/QLoRA training
- Supports Vision-Language Models (VLMs)
- Dataset format: either conversational (`{"messages": [{"role": "user", "content": "..."}]}`) or prompt-completion (`{"prompt": "...", "completion": "..."}`)

SFTTrainer docs: https://huggingface.co/docs/trl/en/sft_trainer

### HuggingFace TRL: DPOTrainer

```python
from datasets import load_dataset
from trl import DPOConfig, DPOTrainer

# Load a preference dataset
# Expected format: {"prompt": "...", "chosen": "...", "rejected": "..."}
dataset = load_dataset("Anthropic/hh-rlhf", split="train")

# Configure DPO training
dpo_config = DPOConfig(
    output_dir="./dpo_output",
    num_train_epochs=1,
    per_device_train_batch_size=2,
    gradient_accumulation_steps=8,
    learning_rate=5e-7,        # Much lower LR than SFT
    lr_scheduler_type="cosine",
    warmup_ratio=0.1,
    bf16=True,
    max_length=1024,
    max_prompt_length=512,
    beta=0.1,                  # KL penalty strength
    logging_steps=10,
    save_strategy="epoch",
)

trainer = DPOTrainer(
    model="my-sft-model",          # Start from SFT checkpoint
    ref_model="my-sft-model",      # Reference model (or None to use implicit)
    args=dpo_config,
    train_dataset=dataset,
)

trainer.train()
```

**Key DPOTrainer features:**
- Handles reference model management (can share weights with gradient-disabled copy)
- Supports conversational and standard dataset formats
- The `beta` parameter controls the deviation from the reference model (higher = more conservative)
- Supports fine-tuning VLMs with vision datasets
- Can use `ref_model=None` for implicit reference (uses first epoch weights)

DPOTrainer docs: https://huggingface.co/docs/trl/dpo_trainer

**TRL also provides trainers for other alignment methods:**
- `PPOTrainer` for classic RLHF with PPO
- `GRPOTrainer` for Group Relative Policy Optimization
- `RewardTrainer` for training reward models
- `ORPOTrainer`, `KTOTrainer`, `CPOTrainer`, etc.

### LoRA Configuration with PEFT

```python
from peft import LoraConfig, get_peft_model, TaskType
from transformers import AutoModelForCausalLM

# Load base model
model = AutoModelForCausalLM.from_pretrained(
    "meta-llama/Llama-3-8B",
    torch_dtype=torch.bfloat16,
    device_map="auto",
)

# Define LoRA configuration
lora_config = LoraConfig(
    task_type=TaskType.CAUSAL_LM,
    r=16,                          # Rank: 8, 16, 32, 64 are common choices
    lora_alpha=32,                 # Scaling factor (alpha/r = effective LR multiplier)
    lora_dropout=0.05,             # Dropout on LoRA layers
    target_modules=[               # Apply to all linear layers
        "q_proj", "k_proj", "v_proj", "o_proj",
        "gate_proj", "up_proj", "down_proj",
    ],
    bias="none",                   # Don't train biases
)

# Apply LoRA
model = get_peft_model(model, lora_config)
model.print_trainable_parameters()
# Output: trainable params: 13,631,488 || all params: 8,043,151,360 || trainable%: 0.17%
```

**QLoRA configuration:**

```python
from transformers import BitsAndBytesConfig
import torch

# 4-bit quantization config
bnb_config = BitsAndBytesConfig(
    load_in_4bit=True,
    bnb_4bit_quant_type="nf4",           # NormalFloat4 quantization
    bnb_4bit_compute_dtype=torch.bfloat16,
    bnb_4bit_use_double_quant=True,       # Double quantization
)

# Load quantized model
model = AutoModelForCausalLM.from_pretrained(
    "meta-llama/Llama-3-8B",
    quantization_config=bnb_config,
    device_map="auto",
)

# Apply LoRA (same config as above)
model = get_peft_model(model, lora_config)
```

**Integrating LoRA/QLoRA with SFTTrainer:**

```python
from trl import SFTConfig, SFTTrainer
from peft import LoraConfig

lora_config = LoraConfig(
    r=16,
    lora_alpha=32,
    target_modules="all-linear",  # Shorthand for all linear layers
    lora_dropout=0.05,
    task_type="CAUSAL_LM",
)

trainer = SFTTrainer(
    model="meta-llama/Llama-3-8B",
    args=sft_config,
    train_dataset=dataset,
    peft_config=lora_config,      # Pass PEFT config directly
)
```

### Axolotl Framework

Axolotl is a configuration-driven fine-tuning framework that wraps HuggingFace libraries, making it easy to set up complex training runs with a single YAML file.

GitHub: https://github.com/axolotl-ai-cloud/axolotl
Documentation: https://docs.axolotl.ai/
Website: https://axolotl.ai/

**Example Axolotl YAML configuration (QLoRA SFT):**

```yaml
base_model: meta-llama/Llama-3-8B
model_type: LlamaForCausalLM
tokenizer_type: AutoTokenizer

load_in_4bit: true
adapter: qlora
lora_r: 32
lora_alpha: 64
lora_dropout: 0.05
lora_target_linear: true    # Apply to all linear layers

datasets:
  - path: tatsu-lab/alpaca
    type: alpaca

sequence_len: 2048
sample_packing: true         # Pack multiple examples per sequence

gradient_accumulation_steps: 4
micro_batch_size: 2
num_epochs: 3
learning_rate: 2e-4
lr_scheduler: cosine
warmup_steps: 100
optimizer: adamw_bnb_8bit

bf16: auto
tf32: true
flash_attention: true

output_dir: ./outputs/qlora-alpaca
```

**Key Axolotl features (as of early 2025):**
- Single YAML configuration for the entire training pipeline
- Supports SFT, DPO, RLHF, reward modeling, GRPO, and process reward modeling
- Built-in support for LoRA, QLoRA, full fine-tuning
- Sample packing (multipacking) for efficient GPU utilization
- Flash Attention, xformers, and other optimizations
- Multi-GPU training via FSDP and DeepSpeed
- Supports multimodal model fine-tuning (beta)
- Large library of example configs for popular models

### Unsloth

Unsloth is a performance-focused library that provides 2x faster LoRA/QLoRA training with 70% less memory by using custom Triton GPU kernels. It replaces standard PyTorch operations with hand-optimized implementations.

GitHub: https://github.com/unslothai/unsloth
Website: https://unsloth.ai/
Documentation: https://docs.unsloth.ai/

**Key features:**
- 2x faster training, 70% less VRAM compared to standard HuggingFace training
- Fully compatible with HuggingFace ecosystem (PEFT, TRL, transformers)
- Fine-tune a 7B model with less than 15 GB VRAM
- Custom Triton kernels for RoPE, MLP, and cross-entropy
- Padding-free training and packing support

**Example Unsloth usage:**

```python
from unsloth import FastLanguageModel

model, tokenizer = FastLanguageModel.from_pretrained(
    model_name="unsloth/Llama-3-8B",
    max_seq_length=2048,
    load_in_4bit=True,
)

model = FastLanguageModel.get_peft_model(
    model,
    r=16,
    lora_alpha=16,
    target_modules=["q_proj", "k_proj", "v_proj", "o_proj",
                     "gate_proj", "up_proj", "down_proj"],
    lora_dropout=0,
    bias="none",
)

# Then use with TRL SFTTrainer as normal
```

HuggingFace blog on Unsloth + TRL: https://huggingface.co/blog/unsloth-trl

---

## Practical Considerations

### Hardware Requirements

**Memory estimation rules of thumb:**

| Method | VRAM Formula (approx) | 7B Model | 13B Model | 70B Model |
|---|---|---|---|---|
| Full FT (FP16) | ~16 GB per 1B params | ~112 GB | ~208 GB | ~1,120 GB |
| Full FT (BF16 + DeepSpeed ZeRO-3) | Distributed across GPUs | 4x A100-40GB | 8x A100-40GB | 16x A100-80GB |
| LoRA (FP16 base) | ~2.5 GB per 1B params | ~18 GB | ~35 GB | ~175 GB |
| QLoRA (NF4 base) | ~0.75-1.2 GB per 1B params | ~6-10 GB | ~12-16 GB | ~40-48 GB |

**Recommended GPU setups by model size:**

| Model Size | Budget Option | Standard Option | High-Performance |
|---|---|---|---|
| 7B (QLoRA) | RTX 3090 (24 GB) | RTX 4090 (24 GB) | A100-40GB |
| 13B (QLoRA) | RTX 4090 (24 GB) | A100-40GB | A100-80GB |
| 7B (LoRA FP16) | RTX 4090 (24 GB) | A100-40GB | A100-80GB |
| 70B (QLoRA) | A100-80GB (single) | 2x A100-80GB | 4x A100-80GB |
| 70B (Full FT) | 8x A100-80GB | 8x H100-80GB | 16x H100-80GB |

**Cloud GPU pricing (approximate as of 2025):**
- A100-40GB: $1-2/hr on cloud providers like RunPod, Lambda, or vast.ai
- A100-80GB: $1.5-3/hr
- H100-80GB: $2.5-5/hr
- RTX 4090 (consumer): $1,600-2,000 purchase price

### Hyperparameter Recommendations

**LoRA hyperparameters:**

| Parameter | Recommended Range | Notes |
|---|---|---|
| `r` (rank) | 16-64 | Start with 16; increase if underfitting. Higher rank = more capacity but more parameters |
| `lora_alpha` | 2 * r | A common heuristic; alpha/r is the effective scaling factor |
| `lora_dropout` | 0.0-0.1 | 0.05 is a safe default; some recent work suggests 0 is fine |
| `target_modules` | All linear layers | Apply to q, k, v, o, gate, up, down projections for best results |
| `learning_rate` | 1e-4 to 3e-4 | Higher than full FT due to fewer trainable params |
| `lr_scheduler` | cosine | With warmup ratio of 0.03-0.1 |
| `epochs` | 1-3 | More epochs risk overfitting on small datasets |
| `batch_size` | 4-16 (effective) | Use gradient accumulation to reach target effective batch size |

**DPO hyperparameters:**

| Parameter | Recommended Range | Notes |
|---|---|---|
| `beta` | 0.05-0.5 | Controls deviation from reference model. Start with 0.1 |
| `learning_rate` | 1e-7 to 5e-6 | Much lower than SFT to prevent catastrophic forgetting |
| `epochs` | 1-2 | DPO is sensitive to overfitting |

**Practical tips from Sebastian Raschka's experiments:**

1. Apply LoRA to all layers, not just attention query/value matrices
2. Multi-epoch training on static datasets often hurts -- overfitting is common
3. Optimizer choice (AdamW vs SGD+scheduler) matters less than expected
4. Training results are remarkably consistent across random seeds
5. Higher rank does not always help -- diminishing returns above r=64 for most tasks

Sebastian Raschka's LoRA tips: https://magazine.sebastianraschka.com/p/practical-tips-for-finetuning-llms
Sebastian Raschka's LoRA explainer: https://sebastianraschka.com/blog/2023/llm-finetuning-lora.html

### Evaluation: MT-Bench and AlpacaEval

Evaluating fine-tuned models is challenging because traditional NLP benchmarks (accuracy on multiple-choice) do not capture open-ended generation quality.

**MT-Bench:**
- Multi-turn benchmark with 80 questions across 8 categories (writing, roleplay, extraction, reasoning, math, coding, knowledge, STEM)
- Uses GPT-4 as a judge to score responses on a 1-10 scale
- Tests multi-turn capability: each question has a follow-up
- Agreement with human judgments is over 80%
- Reference: https://arxiv.org/abs/2306.05685 (Zheng et al., "Judging LLM-as-a-Judge with MT-Bench and Chatbot Arena")
- GitHub: https://github.com/lm-sys/FastChat/tree/main/fastchat/llm_judge

**AlpacaEval:**
- 805 instructions from the Alpaca dataset
- Uses GPT-4-Turbo as a judge comparing model outputs against a reference model
- Reports "win rate" -- how often the model's response is preferred over the baseline
- AlpacaEval 2.0 adds length-controlled win rates to debias against verbose responses
- Fast (~5 min), cheap (~$10), and highly correlated with Chatbot Arena rankings
- GitHub: https://github.com/tatsu-lab/alpaca_eval
- Length-controlled variant paper: https://arxiv.org/abs/2404.04475

**Chatbot Arena (LMSYS):**
- Human evaluation at scale: anonymous users chat with two models side-by-side and pick the better one
- Uses Elo ratings (like chess) computed from 200,000+ votes
- Considered the gold standard for LLM evaluation
- Leaderboard: https://chat.lmsys.org/
- Paper: https://arxiv.org/abs/2403.04132

**Other relevant benchmarks for fine-tuned models:**
- **IFEval** (instruction following): tests whether the model follows specific formatting/content constraints. https://arxiv.org/abs/2311.07911
- **Arena-Hard-Auto**: automated version of Chatbot Arena using difficult prompts; 89.1% agreement with Arena rankings. https://github.com/lm-sys/arena-hard-auto
- **WildBench**: evaluation on real-world user queries. https://arxiv.org/abs/2406.04770

---

## Key Papers and Resources

### Foundational Papers

| Paper | Authors | Year | Topic | Link |
|---|---|---|---|---|
| Training language models to follow instructions with human feedback (InstructGPT) | Ouyang et al. | 2022 | RLHF pipeline, the blueprint | https://arxiv.org/abs/2203.02155 |
| LoRA: Low-Rank Adaptation of Large Language Models | Hu et al. | 2021 | Parameter-efficient fine-tuning | https://arxiv.org/abs/2106.09685 |
| QLoRA: Efficient Finetuning of Quantized LLMs | Dettmers et al. | 2023 | 4-bit quantized LoRA | https://arxiv.org/abs/2305.14314 |
| Direct Preference Optimization (DPO) | Rafailov et al. | 2023 | Simpler alternative to PPO for alignment | https://arxiv.org/abs/2305.18290 |
| Proximal Policy Optimization Algorithms (PPO) | Schulman et al. | 2017 | The RL algorithm used in RLHF | https://arxiv.org/abs/1707.06347 |
| Constitutional AI: Harmlessness from AI Feedback | Bai et al. | 2022 | AI self-supervision for alignment | https://arxiv.org/abs/2212.08073 |
| LIMA: Less Is More for Alignment | Zhou et al. | 2023 | Superficial alignment hypothesis | https://arxiv.org/abs/2305.11206 |

### Additional Important Papers

| Paper | Authors | Year | Topic | Link |
|---|---|---|---|---|
| Fine-Tuning Language Models from Human Preferences | Ziegler et al. | 2019 | Early RLHF work | https://arxiv.org/abs/1909.08593 |
| Learning to Summarize from Human Feedback | Stiennon et al. | 2020 | RLHF for summarization | https://arxiv.org/abs/2009.01325 |
| Self-Instruct: Aligning LMs with Self-Generated Instructions | Wang et al. | 2023 | Synthetic instruction generation | https://arxiv.org/abs/2212.10560 |
| Llama 2: Open Foundation and Fine-Tuned Chat Models | Touvron et al. | 2023 | Meta's RLHF process | https://arxiv.org/abs/2307.09288 |
| Zephyr: Direct Distillation of LM Alignment | Tunstall et al. | 2023 | DPO on distilled preferences | https://arxiv.org/abs/2310.16944 |

### Libraries and Tools

| Tool | Description | Link |
|---|---|---|
| HuggingFace TRL | Full post-training library (SFT, DPO, PPO, GRPO, reward modeling) | https://github.com/huggingface/trl |
| HuggingFace PEFT | Parameter-efficient fine-tuning (LoRA, adapters, prefix tuning) | https://github.com/huggingface/peft |
| Axolotl | Config-driven fine-tuning framework | https://github.com/axolotl-ai-cloud/axolotl |
| Unsloth | 2x faster LoRA/QLoRA with custom Triton kernels | https://github.com/unslothai/unsloth |
| LLaMA-Factory | Unified fine-tuning framework with web UI | https://github.com/hiyouga/LLaMA-Factory |
| OpenRLHF | High-performance RLHF framework with Ray | https://github.com/OpenRLHF/OpenRLHF |

### Tutorials, Blog Posts, and Guides

| Resource | Author | Description | Link |
|---|---|---|---|
| RLHF: Reinforcement Learning from Human Feedback | Chip Huyen | Comprehensive RLHF explainer covering all 3 phases | https://huyenchip.com/2023/05/02/rlhf.html |
| Illustrating RLHF | HuggingFace | Visual walkthrough of the RLHF pipeline | https://huggingface.co/blog/rlhf |
| Practical Tips for Finetuning LLMs Using LoRA | Sebastian Raschka | Empirical LoRA hyperparameter recommendations | https://magazine.sebastianraschka.com/p/practical-tips-for-finetuning-llms |
| Parameter-Efficient LLM Finetuning With LoRA | Sebastian Raschka | Technical LoRA explainer with code | https://sebastianraschka.com/blog/2023/llm-finetuning-lora.html |
| StackLLaMA: Train LLaMA with RLHF | HuggingFace | Hands-on RLHF tutorial | https://huggingface.co/blog/stackllama |
| Fine-tune LLMs with TRL | HuggingFace | TRL quickstart guide | https://huggingface.co/docs/trl/en/quickstart |
| Unsloth + TRL Integration | HuggingFace | 2x faster fine-tuning guide | https://huggingface.co/blog/unsloth-trl |
| LoRA Hyperparameters Guide | Unsloth | Practical hyperparameter selection | https://unsloth.ai/docs/get-started/fine-tuning-llms-guide/lora-hyperparameters-guide |
| HuggingFace LLM Course: Chat Templates | HuggingFace | Understanding and using chat templates | https://huggingface.co/learn/llm-course/chapter11/2 |

### Datasets

| Dataset | Description | Link |
|---|---|---|
| Stanford Alpaca | 52K synthetic instruction-following examples | https://huggingface.co/datasets/tatsu-lab/alpaca |
| OpenAssistant (OASST1) | 161K human-written messages in 35 languages | https://huggingface.co/datasets/OpenAssistant/oasst1 |
| OpenAssistant (OASST2) | 128K expanded conversation dataset | https://huggingface.co/datasets/OpenAssistant/oasst2 |
| UltraChat 200K | Curated multi-turn dialogues for SFT | https://huggingface.co/datasets/HuggingFaceH4/ultrachat_200k |
| Anthropic HH-RLHF | Human preference data (chosen/rejected pairs) | https://huggingface.co/datasets/Anthropic/hh-rlhf |
| UltraFeedback | 64K prompts with preference annotations | https://huggingface.co/datasets/openbmb/UltraFeedback |
| Databricks Dolly | 15K human-written, commercially licensed | https://huggingface.co/datasets/databricks/databricks-dolly-15k |
| Open Hermes 2.5 | 1M+ diverse instruction examples | https://huggingface.co/datasets/teknium/OpenHermes-2.5 |

---

## Summary: The Full Post-Training Pipeline

```
Pre-trained Base Model (e.g., Llama-3-8B)
    |
    | Stage 1: Supervised Fine-Tuning (SFT)
    | - Train on (instruction, response) pairs
    | - Use LoRA/QLoRA for efficiency
    | - Apply proper chat template
    | - Result: follows instructions, engages in dialogue
    |
    v
SFT Model (e.g., Llama-3-8B-SFT)
    |
    | Stage 2: Preference Alignment
    |
    |--- Option A: RLHF with PPO
    |    1. Train reward model on human comparisons
    |    2. Optimize policy with PPO + KL penalty
    |    3. Requires 4 models in memory
    |
    |--- Option B: DPO (simpler)
    |    1. Train directly on preference pairs
    |    2. No reward model or RL needed
    |    3. Requires 2 models in memory
    |
    |--- Option C: Constitutional AI
    |    1. AI self-critique and revision
    |    2. AI-generated preference labels
    |    3. RLAIF instead of RLHF
    |
    v
Aligned Model (e.g., Llama-3-8B-Chat)
```

The progression from InstructGPT's complex PPO pipeline to DPO's simplicity represents a major trend in the field: achieving comparable alignment results with less infrastructure, less compute, and less complexity. For most practitioners, the recommended starting point is now SFT with LoRA/QLoRA followed by DPO, using the HuggingFace TRL library.
