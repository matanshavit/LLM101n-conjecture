# Attention and Transformers (Chapters 04-05)

Research document covering Chapters 04 (Attention) and 05 (Transformer) from the LLM101n syllabus.

**Chapter 04 -- Attention**: attention, softmax, positional encoder
**Chapter 05 -- Transformer**: transformer, residual, layernorm, GPT-2

---

## Table of Contents

1. [Core Concepts](#1-core-concepts)
   - [Self-Attention: Query, Key, Value](#11-self-attention-query-key-value)
   - [Scaled Dot-Product Attention](#12-scaled-dot-product-attention)
   - [Multi-Head Attention](#13-multi-head-attention)
   - [Causal Masking](#14-causal-masking)
   - [Positional Encoding](#15-positional-encoding)
   - [The Transformer Architecture (Vaswani 2017)](#16-the-transformer-architecture-vaswani-2017)
   - [Residual Connections](#17-residual-connections)
   - [Layer Normalization](#18-layer-normalization)
   - [Pre-Norm vs Post-Norm](#19-pre-norm-vs-post-norm)
   - [GPT-2: Decoder-Only Architecture](#110-gpt-2-decoder-only-architecture)
2. [Key Resources](#2-key-resources)
   - [Primary Video Lectures](#21-primary-video-lectures)
   - [Foundational Papers](#22-foundational-papers)
   - [Visual and Written Guides](#23-visual-and-written-guides)
   - [Code Repositories](#24-code-repositories)
3. [Implementation References](#3-implementation-references)
   - [nanoGPT model.py Architecture](#31-nanogpt-modelpy-architecture)
   - [Causal Masking in Code](#32-causal-masking-in-code)
   - [Attention Computation in Code](#33-attention-computation-in-code)
   - [GPT-2 Hyperparameters](#34-gpt-2-hyperparameters)
4. [Learning Path](#4-learning-path)

---

## 1. Core Concepts

### 1.1 Self-Attention: Query, Key, Value

Self-attention is the mechanism that allows each token in a sequence to look at every other token and decide how much information to gather from each. The core idea is borrowed from information retrieval: a **query** asks a question, **keys** describe what each token offers, and **values** hold the actual content to be retrieved.

Given an input sequence of token embeddings X (shape: T x d_model), self-attention computes three matrices via learned linear projections:

- **Query (Q)**: Q = X * W_Q -- "What am I looking for?"
- **Key (K)**: K = X * W_K -- "What do I contain?"
- **Value (V)**: V = X * W_V -- "What information do I provide?"

Each token produces a query vector, a key vector, and a value vector. Attention scores are computed by taking the dot product of a token's query with every token's key. High dot products indicate relevance. These scores are then used to create a weighted sum of value vectors, producing a context-aware representation for each token.

The key insight is that Q, K, and V are all derived from the same input sequence (hence "self"-attention), but through different learned projections. This allows the network to learn different aspects of each token for querying vs. being queried vs. providing content.

### 1.2 Scaled Dot-Product Attention

The full attention formula from "Attention Is All You Need":

```
Attention(Q, K, V) = softmax(Q * K^T / sqrt(d_k)) * V
```

Step by step:

1. **Dot product** Q * K^T: produces a T x T matrix of raw attention scores (how much each token attends to every other token).
2. **Scale** by 1/sqrt(d_k): divides by the square root of the key dimension.
3. **Softmax**: converts scores to probabilities (each row sums to 1).
4. **Weighted sum**: multiply the attention weights by V to produce output.

**Why scale by sqrt(d_k)?** Without scaling, when d_k is large, the dot products grow in magnitude. If q and k have elements drawn from a standard normal distribution, the dot product has mean 0 and variance d_k. Large dot products push softmax into regions with extremely small gradients (the output becomes essentially one-hot), which makes learning very slow. Dividing by sqrt(d_k) normalizes the variance of the dot products back to 1, keeping softmax in a gradient-friendly regime regardless of the dimensionality.

**Softmax** converts a vector of real numbers into a probability distribution:

```
softmax(z_i) = exp(z_i) / sum_j(exp(z_j))
```

It is differentiable, which allows gradient-based learning of attention patterns. In practice, a numerically stable version subtracts the maximum value before exponentiation to prevent overflow.

### 1.3 Multi-Head Attention

Rather than computing a single attention function, multi-head attention runs h attention operations in parallel, each with its own learned projections:

```
MultiHead(Q, K, V) = Concat(head_1, ..., head_h) * W_O
where head_i = Attention(Q * W_Q_i, K * W_K_i, V * W_V_i)
```

Each head operates on a subspace of dimension d_k = d_model / h. For GPT-2 Small with d_model=768 and h=12, each head works with 64-dimensional vectors.

**Why multiple heads?** Different heads can learn to attend to different types of relationships:
- One head might track syntactic dependencies (subject-verb agreement).
- Another might capture positional patterns (nearby tokens).
- Another might learn semantic relationships (word associations).

The outputs of all heads are concatenated and linearly projected back to d_model dimensions, producing a single representation that combines insights from all heads.

### 1.4 Causal Masking

In autoregressive language models (like GPT), a token at position t should only attend to tokens at positions <= t. This prevents the model from "seeing the future" during training, which would make next-token prediction trivial and useless.

Causal masking is implemented by setting attention scores for future positions to negative infinity before softmax, so they become zero after softmax:

```
scores[i][j] = -inf  for all j > i
```

This creates a lower-triangular attention pattern. The mask is typically stored as a buffer (not a learned parameter) and applied during every forward pass. In PyTorch's Flash Attention, this is handled efficiently via the `is_causal=True` flag.

### 1.5 Positional Encoding

Transformers process all tokens in parallel -- unlike RNNs, they have no inherent notion of sequence order. Positional encoding injects position information so the model can distinguish "the cat sat" from "sat the cat."

Two main approaches:

**Sinusoidal (original Transformer, Vaswani 2017):**

```
PE(pos, 2i)   = sin(pos / 10000^(2i/d_model))
PE(pos, 2i+1) = cos(pos / 10000^(2i/d_model))
```

Each dimension uses a sinusoid of a different frequency. This is deterministic (no learned parameters) and can generalize to unseen sequence lengths because position t+k can be expressed as a linear function of position t for any fixed offset k.

**Learned positional embeddings (GPT-2, BERT):**

A lookup table of shape (max_seq_len, d_model) is trained alongside the model. Position i gets embedding P[i], which is added to the token embedding. This is more flexible -- the model can learn arbitrary positional patterns -- but cannot extrapolate beyond the maximum training length.

GPT-2 uses learned positional embeddings with a maximum context length of 1024 tokens.

### 1.6 The Transformer Architecture (Vaswani 2017)

The original Transformer from "Attention Is All You Need" uses an **encoder-decoder** architecture designed for sequence-to-sequence tasks like machine translation:

**Encoder** (processes the input sequence):
- Stack of N identical layers, each containing:
  1. Multi-head self-attention (bidirectional -- each token attends to all tokens)
  2. Position-wise feed-forward network (two linear layers with a nonlinearity)
  3. Residual connections and layer normalization around each sub-layer

**Decoder** (generates the output sequence):
- Stack of N identical layers, each containing:
  1. Masked multi-head self-attention (causal -- prevents looking ahead)
  2. Multi-head cross-attention (queries from decoder, keys/values from encoder output)
  3. Position-wise feed-forward network
  4. Residual connections and layer normalization around each sub-layer

The original Transformer uses N=6 layers, d_model=512, h=8 heads, d_ff=2048 (feed-forward inner dimension), totaling approximately 65M parameters.

The feed-forward network in each layer is:

```
FFN(x) = max(0, x * W_1 + b_1) * W_2 + b_2
```

This is applied identically to each position but with different learned weights per layer. The inner dimension (d_ff=2048) is typically 4x the model dimension (d_model=512), creating a "bottleneck" pattern: expand, apply nonlinearity, project back.

### 1.7 Residual Connections

Each sub-layer (attention or feed-forward) is wrapped with a residual (skip) connection:

```
output = x + Sublayer(x)
```

Residual connections solve the degradation problem in deep networks: they allow gradients to flow directly through the identity path, making it easier to train very deep models. Without them, gradients attenuate through each layer and deep transformers (12+ layers) become extremely difficult to train.

In a transformer with L layers, the residual stream can be thought of as a "highway" that carries information forward. Each attention or MLP layer reads from and writes to this stream, adding incremental updates rather than completely transforming the representation.

### 1.8 Layer Normalization

Layer normalization normalizes activations across the feature dimension for each individual example (unlike batch normalization, which normalizes across the batch dimension):

```
LayerNorm(x) = gamma * (x - mean(x)) / sqrt(var(x) + epsilon) + beta
```

Where gamma (scale) and beta (shift) are learned parameters, and epsilon is a small constant for numerical stability.

Layer normalization stabilizes training by keeping activations in a consistent range, which prevents internal covariate shift and allows higher learning rates. Unlike batch normalization, it works identically during training and inference and does not depend on batch size, making it well-suited for variable-length sequences and autoregressive generation.

### 1.9 Pre-Norm vs Post-Norm

The placement of layer normalization relative to the sub-layer is a critical architectural choice:

**Post-Norm** (original Transformer):
```
output = LayerNorm(x + Sublayer(x))
```
Normalization comes after the residual addition. This is what the original "Attention Is All You Need" paper uses. It can require careful learning rate warmup for stable training, especially in deeper models.

**Pre-Norm** (GPT-2 and most modern LLMs):
```
output = x + Sublayer(LayerNorm(x))
```
Normalization comes before the sub-layer, inside the residual path. The residual connection passes through untouched, providing a clean gradient highway.

**Why pre-norm became standard:**
- More stable training: gradients flow through the residual path without being distorted by normalization.
- Reduces or eliminates the need for learning rate warmup schedules.
- Enables training of much deeper models (24, 36, 48+ layers) without gradient instability.
- Empirically, pre-norm converges faster and more reliably.

GPT-2 adopted pre-norm, and virtually all subsequent large language models (GPT-3, LLaMA, Mistral, etc.) followed suit. In nanoGPT, the Block class implements pre-norm:

```python
class Block(nn.Module):
    def forward(self, x):
        x = x + self.attn(self.ln_1(x))   # pre-norm before attention
        x = x + self.mlp(self.ln_2(x))    # pre-norm before MLP
        return x
```

GPT-2 also adds a final layer normalization after the last transformer block, before the output projection. This is sometimes called "final LN" and helps stabilize the output distribution.

### 1.10 GPT-2: Decoder-Only Architecture

GPT-2 (Radford et al., 2019) simplifies the Transformer by removing the encoder entirely, using only the decoder stack. This "decoder-only" design is natural for language modeling: the model generates text one token at a time, always attending only to preceding tokens.

**Architecture:**
1. **Token embedding**: vocabulary of 50,257 tokens, each mapped to a d_model-dimensional vector.
2. **Positional embedding**: learned embeddings for positions 0 through 1023.
3. **N transformer blocks**, each containing:
   - Layer normalization (pre-norm)
   - Multi-head causal self-attention
   - Layer normalization (pre-norm)
   - Feed-forward network (with GELU activation instead of ReLU)
4. **Final layer normalization**
5. **Linear output projection** (weight-tied with token embedding matrix)

**Key differences from the original Transformer:**
- Decoder-only (no encoder, no cross-attention)
- Pre-norm instead of post-norm
- GELU activation instead of ReLU in the feed-forward network
- Learned positional embeddings instead of sinusoidal
- Weight tying between input token embeddings and output projection

**Weight tying** means the output linear layer that maps from d_model to vocabulary size shares its weight matrix with the input token embedding. This reduces parameter count and acts as a regularizer, since the model is forced to use the same representation space for input and output.

---

## 2. Key Resources

### 2.1 Primary Video Lectures

**Andrej Karpathy -- "Let's build GPT: from scratch, in code, spelled out"** (1h56m)
- YouTube: https://www.youtube.com/watch?v=kCc8FmEb1nY
- Companion code: https://github.com/karpathy/ng-video-lecture
- The single best resource for understanding transformers through implementation. Builds a character-level GPT from scratch on the tiny Shakespeare dataset, covering tokenization, bigram models, self-attention, multi-head attention, residual connections, layer normalization, and the full transformer block. Ends with a working model that is the core of nanoGPT. Part of the "Neural Networks: Zero to Hero" series.

**Andrej Karpathy -- "Let's reproduce GPT-2 (124M)"** (4h)
- YouTube: https://www.youtube.com/watch?v=l8pRSuU81PU
- Companion code: https://github.com/karpathy/build-nanogpt
- A follow-up that takes the conceptual GPT from the previous video and scales it to reproduce the full GPT-2 (124M) model. Covers production-quality training code, performance optimization, hyperparameter selection, and validation against OpenAI's original weights.

**3Blue1Brown -- "But what is a GPT? Visual intro to Transformers"** (Chapter 5, Deep Learning series)
- YouTube: https://www.youtube.com/watch?v=wjZofJX0v4M
- Website: https://www.3blue1brown.com/lessons/gpt
- Exceptional visual explanation of the high-level transformer architecture, token embeddings, and how the pieces fit together. Best watched before diving into implementation details.

**3Blue1Brown -- "Attention in transformers, visually explained"** (Chapter 6, Deep Learning series)
- YouTube: https://www.youtube.com/watch?v=eMlx5fFNoYc
- Website: https://www.3blue1brown.com/lessons/attention
- Deep visual dive into the attention mechanism specifically. Explains Q/K/V matrices, how attention scores are computed, and why multi-head attention works, using clear geometric intuitions (e.g., how "mole" gets different representations depending on context).

**Karpathy's Full "Neural Networks: Zero to Hero" Series:**
- Course page: https://karpathy.ai/zero-to-hero.html
- Full playlist context (lectures 1-8), with the GPT lecture being #7.

### 2.2 Foundational Papers

**"Attention Is All You Need"** -- Vaswani et al., 2017
- Paper: https://arxiv.org/abs/1706.03762
- PDF: https://arxiv.org/pdf/1706.03762
- The paper that introduced the Transformer architecture. Proposed replacing recurrence entirely with self-attention, demonstrating superior performance on machine translation while being far more parallelizable. Introduced scaled dot-product attention, multi-head attention, sinusoidal positional encoding, and the encoder-decoder transformer stack. The foundation of all modern LLMs.

**"Language Models are Unsupervised Multitask Learners"** (GPT-2) -- Radford et al., 2019
- Paper (PDF): https://cdn.openai.com/better-language-models/language_models_are_unsupervised_multitask_learners.pdf
- OpenAI blog: https://openai.com/research/better-language-models
- Code: https://github.com/openai/gpt-2
- Demonstrated that scaling up a decoder-only transformer and training it on diverse web text (WebText, 40GB) produces a model capable of performing multiple NLP tasks without explicit fine-tuning. The largest model (1.5B parameters) achieved state-of-the-art on several benchmarks in a zero-shot setting.

**"Improving Language Understanding by Generative Pre-Training"** (GPT-1) -- Radford et al., 2018
- Paper (PDF): https://cdn.openai.com/research-covers/language-unsupervised/language_understanding_paper.pdf
- Established the "pretrain then fine-tune" paradigm for language models using a decoder-only transformer. Understanding GPT-1 provides context for GPT-2's architectural choices.

**"On Layer Normalization in the Transformer Architecture"** -- Xiong et al., 2020
- Paper: https://arxiv.org/abs/2002.04745
- Formally analyzes pre-norm vs post-norm placement and provides theoretical justification for why pre-norm leads to more stable training.

### 2.3 Visual and Written Guides

**Jay Alammar -- "The Illustrated Transformer"**
- URL: https://jalammar.github.io/illustrated-transformer/
- The gold standard visual guide to the Transformer. Step-by-step diagrams of self-attention computation, multi-head attention, the encoder-decoder structure, and positional encoding. Extremely clear for building geometric intuition.

**Jay Alammar -- "The Illustrated GPT-2"**
- URL: https://jalammar.github.io/illustrated-gpt2/
- Visual walkthrough of the GPT-2 architecture specifically, showing how the decoder-only design works for language modeling, how tokens flow through the layers, and the differences from the original Transformer.

**Lilian Weng -- "Attention? Attention!"**
- URL: https://lilianweng.github.io/posts/2018-06-24-attention/
- Comprehensive survey of attention mechanisms, from early sequence-to-sequence attention through self-attention. Excellent for understanding the historical progression and mathematical foundations.

**Lilian Weng -- "The Transformer Family Version 2.0"**
- URL: https://lilianweng.github.io/posts/2023-01-27-the-transformer-family-v2/
- Expanded survey covering architectural variations, efficiency improvements, and modern developments in transformer design. Useful for understanding where the standard transformer fits in the broader landscape.

**Harvard NLP -- "The Annotated Transformer"**
- URL: https://nlp.seas.harvard.edu/annotated-transformer/
- GitHub: https://github.com/harvardnlp/annotated-transformer
- Colab: https://colab.research.google.com/github/harvardnlp/annotated-transformer/blob/master/AnnotatedTransformer.ipynb
- A line-by-line annotated PyTorch implementation of the original "Attention Is All You Need" paper. Pairs prose explanations with working code. Covers the full encoder-decoder transformer including training. Originally by Alexander Rush; updated in 2022 with modern PyTorch conventions.

**Amirhossein Kazemnejad -- "Transformer Architecture: The Positional Encoding"**
- URL: https://kazemnejad.com/blog/transformer_architecture_positional_encoding/
- In-depth exploration of sinusoidal positional encoding: why it works, how relative position information is encoded, and the mathematical properties that make it effective.

**Dive into Deep Learning -- Attention Mechanisms Chapter**
- URL: https://d2l.ai/chapter_attention-mechanisms-and-transformers/index.html
- Textbook-style coverage with interactive code. Covers attention scoring functions, multi-head attention, self-attention, and the full transformer, with runnable examples.

### 2.4 Code Repositories

**nanoGPT** -- Andrej Karpathy
- Repository: https://github.com/karpathy/nanoGPT
- model.py: https://github.com/karpathy/nanoGPT/blob/master/model.py
- The simplest, fastest repository for training/finetuning medium-sized GPTs. The entire model is defined in approximately 300 lines. Can load and fine-tune GPT-2 weights from OpenAI. Reproduces GPT-2 (124M) on OpenWebText in approximately 4 days on 8xA100.

**build-nanogpt** -- Andrej Karpathy
- Repository: https://github.com/karpathy/build-nanogpt
- train_gpt2.py: https://github.com/karpathy/build-nanogpt/blob/master/train_gpt2.py
- Companion code for the "Let's reproduce GPT-2" video. Single-file implementation that builds up from scratch to a full GPT-2 training run.

**ng-video-lecture** -- Andrej Karpathy
- Repository: https://github.com/karpathy/ng-video-lecture
- Companion code for the "Let's build GPT" video. Character-level GPT trained on tiny Shakespeare.

**minGPT** -- Andrej Karpathy
- Repository: https://github.com/karpathy/minGPT
- The predecessor to nanoGPT, more focused on education and clarity. Clean, readable GPT implementation. While deprecated in favor of nanoGPT, it remains an excellent learning resource.

**OpenAI GPT-2 (official)**
- Repository: https://github.com/openai/gpt-2
- Original GPT-2 code release from OpenAI. TensorFlow-based. Useful as a reference for the exact architecture and hyperparameters.

---

## 3. Implementation References

### 3.1 nanoGPT model.py Architecture

The nanoGPT model.py (~300 lines) defines the complete GPT architecture with these classes:

**`GPTConfig`** -- Dataclass holding all hyperparameters:
```python
@dataclass
class GPTConfig:
    block_size: int = 1024     # max sequence length
    vocab_size: int = 50304    # GPT-2 vocab (50257 rounded up for efficiency)
    n_layer: int = 12          # number of transformer blocks
    n_head: int = 12           # number of attention heads
    n_embd: int = 768          # embedding dimension
    dropout: float = 0.0       # dropout rate
    bias: bool = True          # use bias in linear layers and LayerNorm
```

**`CausalSelfAttention`** -- Multi-head causal self-attention:
- Single combined linear projection for Q, K, V: `nn.Linear(n_embd, 3 * n_embd)`
- Splits output into Q, K, V and reshapes for multi-head processing
- Applies causal mask (either via Flash Attention or manual mask)
- Output projection and residual dropout

**`MLP`** -- Position-wise feed-forward network:
- Linear expansion: n_embd -> 4 * n_embd
- GELU activation
- Linear projection: 4 * n_embd -> n_embd
- Dropout

**`Block`** -- Single transformer block with pre-norm:
- LayerNorm -> CausalSelfAttention -> residual addition
- LayerNorm -> MLP -> residual addition

**`GPT`** -- Full model:
- Token embedding + positional embedding
- Stack of N Blocks
- Final LayerNorm
- Linear output head (weight-tied with token embedding)

### 3.2 Causal Masking in Code

nanoGPT implements causal masking in two paths:

**Flash Attention path** (PyTorch >= 2.0, preferred):
```python
y = torch.nn.functional.scaled_dot_product_attention(
    q, k, v, attn_mask=None, dropout_p=self.dropout, is_causal=True
)
```
The `is_causal=True` flag handles masking internally with fused CUDA kernels, providing significant speedup and memory savings (no need to materialize the full T x T attention matrix).

**Manual attention path** (fallback):
```python
# Compute scaled dot-product attention scores
att = (q @ k.transpose(-2, -1)) * (1.0 / math.sqrt(k.size(-1)))
# Apply causal mask: set future positions to -inf
att = att.masked_fill(self.bias[:, :, :T, :T] == 0, float('-inf'))
# Softmax to get attention weights
att = F.softmax(att, dim=-1)
# Apply dropout
att = self.attn_dropout(att)
# Weighted sum of values
y = att @ v
```

The causal mask `self.bias` is registered as a buffer (not a parameter) during initialization:
```python
self.register_buffer("bias",
    torch.tril(torch.ones(config.block_size, config.block_size))
    .view(1, 1, config.block_size, config.block_size))
```
`torch.tril` creates a lower-triangular matrix of ones -- position i can attend to positions 0 through i, but not i+1 onward.

### 3.3 Attention Computation in Code

The full attention forward pass in CausalSelfAttention, step by step:

```python
def forward(self, x):
    B, T, C = x.size()    # batch, sequence length, embedding dim

    # 1. Compute Q, K, V with a single matrix multiply
    q, k, v = self.c_attn(x).split(self.n_embd, dim=2)

    # 2. Reshape for multi-head: (B, T, n_embd) -> (B, n_head, T, head_size)
    k = k.view(B, T, self.n_head, C // self.n_head).transpose(1, 2)
    q = q.view(B, T, self.n_head, C // self.n_head).transpose(1, 2)
    v = v.view(B, T, self.n_head, C // self.n_head).transpose(1, 2)

    # 3. Attention (flash or manual, as shown above)
    y = ...

    # 4. Reassemble heads: (B, n_head, T, head_size) -> (B, T, n_embd)
    y = y.transpose(1, 2).contiguous().view(B, T, C)

    # 5. Output projection + dropout
    y = self.resid_dropout(self.c_proj(y))
    return y
```

Key observations:
- The combined Q/K/V projection (`c_attn`) is a single matrix multiply, which is more efficient than three separate projections.
- The reshape + transpose puts the head dimension before the sequence dimension, so each head processes the full sequence independently.
- After attention, the heads are concatenated (via view) and linearly projected (`c_proj`) back to d_model.

### 3.4 GPT-2 Hyperparameters

All four GPT-2 model sizes, as defined in nanoGPT's `from_pretrained()` method:

| Model | Parameters | Layers (n_layer) | Heads (n_head) | Embedding dim (n_embd) | Head dim | FF dim (4x) |
|---|---|---|---|---|---|---|
| **gpt2** (Small) | 124M | 12 | 12 | 768 | 64 | 3072 |
| **gpt2-medium** | 350M | 24 | 16 | 1024 | 64 | 4096 |
| **gpt2-large** | 774M | 36 | 20 | 1280 | 64 | 5120 |
| **gpt2-xl** | 1558M | 48 | 25 | 1600 | 64 | 6400 |

Shared across all sizes:
- **Context length (block_size)**: 1024 tokens
- **Vocabulary size**: 50,257 (BPE tokenizer)
- **Activation**: GELU (in feed-forward layers)
- **Positional embeddings**: Learned (1024 x n_embd)
- **Normalization**: Pre-norm (LayerNorm before each sub-layer)
- **Weight tying**: Output projection shares weights with token embedding

Note that every GPT-2 variant has a head dimension of 64 (n_embd / n_head = 64 for all sizes). This is a deliberate design choice: the per-head dimension is kept constant while both the number of heads and layers increase with model size.

---

## 4. Learning Path

A recommended sequence for working through Chapters 04-05, building understanding from intuition to full implementation.

### Phase 1: Build Intuition for Attention

**Goal**: Understand what attention does and why it matters, without worrying about code.

1. **Watch** 3Blue1Brown "But what is a GPT?" (27 min)
   - https://www.youtube.com/watch?v=wjZofJX0v4M
   - Get the high-level picture: what a transformer is, why it exists, how tokens flow through it.

2. **Watch** 3Blue1Brown "Attention in transformers, visually explained" (26 min)
   - https://www.youtube.com/watch?v=eMlx5fFNoYc
   - Develop geometric intuition for Q/K/V, attention scores, and multi-head attention.

3. **Read** Jay Alammar's "The Illustrated Transformer"
   - https://jalammar.github.io/illustrated-transformer/
   - Step through the diagrams. Focus on how a single attention head works, then how multiple heads combine.

### Phase 2: Understand the Math

**Goal**: Be comfortable with the formulas and know why each component exists.

4. **Read** Section 3 of "Attention Is All You Need" (the attention section)
   - https://arxiv.org/abs/1706.03762
   - Focus on Section 3.2 (Scaled Dot-Product Attention) and 3.3 (Multi-Head Attention). Understand the scaling factor, softmax, and the parameter shapes.

5. **Read** Lilian Weng's "Attention? Attention!"
   - https://lilianweng.github.io/posts/2018-06-24-attention/
   - Fills in historical context: how attention evolved from seq2seq models to self-attention.

6. **Optional**: Read Kazemnejad's positional encoding blog post
   - https://kazemnejad.com/blog/transformer_architecture_positional_encoding/
   - Deep dive on why sinusoidal encodings work and how they encode relative positions.

### Phase 3: Implement from Scratch

**Goal**: Write a working GPT and train it on a small dataset.

7. **Watch and code along** with Karpathy's "Let's build GPT" (1h56m)
   - https://www.youtube.com/watch?v=kCc8FmEb1nY
   - Code: https://github.com/karpathy/ng-video-lecture
   - This is the core learning experience. Implement each component yourself: single-head attention, multi-head attention, causal masking, the feed-forward network, residual connections, layer normalization, and the full GPT model. Train on tiny Shakespeare.

8. **Study** nanoGPT model.py
   - https://github.com/karpathy/nanoGPT/blob/master/model.py
   - Compare your implementation to the production-quality version. Note the differences: Flash Attention, combined Q/K/V projection, weight tying, GPT-2 weight loading.

### Phase 4: Scale to GPT-2

**Goal**: Understand how the toy model scales to a real language model.

9. **Read** Jay Alammar's "The Illustrated GPT-2"
   - https://jalammar.github.io/illustrated-gpt2/
   - Understand the decoder-only design, the specific architectural choices (GELU, pre-norm, learned positional embeddings), and how GPT-2 differs from the original Transformer.

10. **Read** the GPT-2 paper
    - https://cdn.openai.com/better-language-models/language_models_are_unsupervised_multitask_learners.pdf
    - Focus on Section 2 (Approach): model architecture, training data (WebText), and the four model sizes.

11. **Watch** Karpathy's "Let's reproduce GPT-2 (124M)" (4h)
    - https://www.youtube.com/watch?v=l8pRSuU81PU
    - Code: https://github.com/karpathy/build-nanogpt
    - Covers production training: data loading, mixed precision, distributed training, hyperparameter tuning, and validation against OpenAI's reference model.

### Phase 5: Deepen Understanding

**Goal**: Fill gaps and explore advanced topics.

12. **Work through** the Harvard NLP Annotated Transformer
    - https://nlp.seas.harvard.edu/annotated-transformer/
    - Provides the full encoder-decoder perspective. Useful for understanding cross-attention and the original architecture, even though GPT-2 only uses the decoder.

13. **Read** Lilian Weng's "The Transformer Family Version 2.0"
    - https://lilianweng.github.io/posts/2023-01-27-the-transformer-family-v2/
    - Survey of architectural variations: sparse attention, linear attention, mixture of experts, and other improvements. Provides context for how the field evolved beyond the original transformer.

14. **Read** "On Layer Normalization in the Transformer Architecture"
    - https://arxiv.org/abs/2002.04745
    - Formal analysis of pre-norm vs post-norm. Understand the theoretical basis for why GPT-2's architectural choice is more stable.

---

## Summary

The core progression for Chapters 04-05 is:

**Chapter 04 (Attention)**: Self-attention computes relevance scores between all pairs of tokens using Q/K/V projections and scaled dot-product attention. Multi-head attention runs multiple attention operations in parallel to capture different types of relationships. Positional encoding provides sequence order information that the attention mechanism itself lacks.

**Chapter 05 (Transformer)**: The transformer stacks attention and feed-forward layers with residual connections and layer normalization. GPT-2 simplifies this to a decoder-only architecture with causal masking, pre-norm, GELU activations, and learned positional embeddings. The full model is implementable in approximately 300 lines of PyTorch (see nanoGPT).

The most important single resource is Karpathy's "Let's build GPT" video, which takes the learner from zero to a working transformer in under two hours of guided implementation.
