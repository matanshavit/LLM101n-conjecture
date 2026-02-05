# Chapters 01 & 03: Bigram Language Models and N-gram Models (MLP)

Research document for the LLM101n community edition, covering the first two modeling chapters in the syllabus:

- **Chapter 01 -- Bigram Language Model** (language modeling)
- **Chapter 03 -- N-gram model** (multi-layer perceptron, matmul, GELU)

These two chapters are grouped together because they represent a natural progression: from the simplest possible language model (bigrams via counting) to a neural network approach (MLPs) that can handle longer contexts, following the exact trajectory Karpathy uses in his makemore video series.

---

## 1. Core Concepts

### 1.1 What Is Language Modeling?

A language model assigns probabilities to sequences of tokens. Given a sequence of tokens (characters, subwords, or words), a language model estimates the probability of the next token. More formally, a language model defines a probability distribution P(x_1, x_2, ..., x_n) over sequences, which by the chain rule of probability decomposes as:

```
P(x_1, x_2, ..., x_n) = P(x_1) * P(x_2 | x_1) * P(x_3 | x_1, x_2) * ... * P(x_n | x_1, ..., x_{n-1})
```

The task of the model is to estimate each of these conditional probabilities. Every modern LLM, from GPT to LLaMA, is fundamentally a language model -- it predicts the next token given a context. The bigram model is the simplest instance of this idea.

### 1.2 Bigram Models (Chapter 01)

A bigram model makes the strongest possible simplifying assumption: the probability of the next token depends only on the immediately preceding token.

```
P(x_i | x_1, ..., x_{i-1}) ≈ P(x_i | x_{i-1})
```

**How it works (counting approach):**

1. Build a 2D count matrix `N` where `N[a][b]` counts how many times token `b` follows token `a` in the training data.
2. Normalize each row to get probabilities: `P(b | a) = N[a][b] / sum(N[a][*])`.
3. To generate text: start with a special start token, sample the next token from the conditional distribution, repeat until a stop token is sampled.

**Key concepts introduced in this context:**
- **Counting matrices**: A 2D tensor where rows represent the preceding character and columns represent the following character.
- **Row normalization / probability tables**: Dividing each row by its sum to convert counts into a valid probability distribution.
- **Sampling**: Drawing from a categorical distribution using `torch.multinomial`.
- **Loss function -- Negative log likelihood (NLL)**: The standard way to evaluate a language model. For a sequence of N tokens, the average NLL is:

```
NLL = -(1/N) * sum(log P(x_i | x_{i-1}))
```

Lower NLL means the model assigns higher probability to the actual data. This is equivalent to cross-entropy loss in the classification setting.

- **Model smoothing**: Adding a small count (e.g., 1) to every entry to avoid zero probabilities and infinite loss.

**Equivalent neural network formulation:** Karpathy also shows that the same bigram model can be expressed as a single-layer neural network with a softmax output, trained with gradient descent on cross-entropy loss. This produces essentially the same result as counting, but introduces the neural network training framework (forward pass, loss computation, backward pass, parameter update) that scales to more complex models.

### 1.3 N-gram Models via MLP (Chapter 03)

The bigram model is limited because it only looks at one character of context. To use more context, one option is to build a trigram, 4-gram, or general n-gram count table, but these tables grow exponentially with context length and become impossibly sparse.

The solution from Bengio et al. (2003) is to use a neural network -- specifically a multi-layer perceptron (MLP) -- to predict the next token from a fixed-size context window of the previous n-1 tokens.

**Architecture (following Bengio et al. 2003):**

1. **Embedding lookup table (C)**: Each token in the vocabulary is mapped to a learned dense vector of dimension `d`. The context of `n-1` tokens is represented by concatenating their embedding vectors, producing a vector of dimension `(n-1) * d`.
2. **Hidden layer**: A linear transformation (`matmul` + bias) followed by a nonlinear activation function. The input is the concatenated embedding vector, and the output is a hidden representation of some chosen size `h`.

   ```
   hidden = activation(W_1 @ concat_embeddings + b_1)
   ```

3. **Output layer**: Another linear transformation mapping from the hidden layer to a vector of size `|V|` (vocabulary size), followed by softmax to produce a probability distribution over the next token.

   ```
   logits = W_2 @ hidden + b_2
   probs = softmax(logits)
   ```

4. **Training**: Minimize the cross-entropy loss (equivalent to negative log likelihood) using gradient descent (typically mini-batch SGD or Adam).

**Key concepts introduced:**

- **Matrix multiplication (matmul)**: The core operation of neural networks. A matrix multiply `W @ x` computes a linear transformation, mapping an input vector `x` to an output vector. Every layer of a neural network is built on matmul. Understanding shapes and broadcasting is essential.
- **GELU activation function**: Gaussian Error Linear Unit, defined as `GELU(x) = x * Phi(x)` where `Phi` is the standard Gaussian CDF. GELU is smoother than ReLU and is used in modern transformers (GPT-2, BERT). It avoids the "dead neuron" problem of ReLU while providing a form of stochastic regularization. Note: Karpathy uses `tanh` in his makemore Part 2 video (following the original Bengio paper), but the LLM101n syllabus lists GELU because that is what modern architectures use. Both serve the same role -- introducing nonlinearity between linear layers.
- **Embeddings**: Learned vector representations of discrete tokens. The embedding table is just a matrix `C` of shape `(vocab_size, embedding_dim)`. Looking up a token's embedding is equivalent to multiplying a one-hot vector by `C`.
- **Train/dev/test splits**: Partitioning data to evaluate generalization, not just memorization.
- **Learning rate tuning**: Finding the right step size for gradient descent, typically by sweeping over values on a log scale.
- **Mini-batch training**: Processing random subsets of the data per gradient step for efficiency and regularization.

### 1.4 Connection to Bengio et al. 2003

The paper "A Neural Probabilistic Language Model" (Bengio, Ducharme, Vincent, Janvin, 2003) is the foundational reference for Chapter 03. Its key contributions:

1. **Learned distributed representations** of words (embeddings), where similar words get similar vectors.
2. **A neural network architecture** for language modeling that can generalize to unseen n-grams by leveraging the similarity structure of embeddings.
3. **Fighting the curse of dimensionality**: Instead of needing to see every possible n-gram in training data, the model generalizes through the continuous embedding space.

Karpathy's makemore Part 2 is an almost direct re-implementation of this paper at the character level.

### 1.5 From Bigrams to Transformers: The Big Picture

These two chapters establish the foundational pattern that repeats throughout the course:

| Concept | Bigram (Ch 01) | N-gram MLP (Ch 03) | Transformer (Ch 05) |
|---|---|---|---|
| Context size | 1 token | Fixed window (n-1) | Full sequence |
| Method | Counting / 1-layer NN | MLP | Self-attention + FFN |
| Parameters | ~V^2 | Embedding + hidden layers | Attention heads + FFN |
| Key paper | -- | Bengio et al. 2003 | Vaswani et al. 2017 |

The progression is: more context handled more efficiently with more sophisticated architectures.

---

## 2. Key Resources with URLs

### 2.1 Primary Resources (Karpathy)

These are the most important resources and should be consumed first.

| Resource | URL | Relevance |
|---|---|---|
| **Makemore Part 1: Bigrams** (1h57m video) | [https://youtu.be/PaCmpygFfXo](https://youtu.be/PaCmpygFfXo) | Directly covers Chapter 01. Builds bigram model from counting and as a neural network. |
| **Makemore Part 2: MLP** (1h15m video) | [https://youtu.be/TCH_1BHY58I](https://youtu.be/TCH_1BHY58I) | Directly covers Chapter 03. Implements the Bengio et al. 2003 MLP language model. |
| **Makemore Part 1 notebook** | [GitHub: nn-zero-to-hero/lectures/makemore/makemore_part1_bigrams.ipynb](https://github.com/karpathy/nn-zero-to-hero/blob/master/lectures/makemore/makemore_part1_bigrams.ipynb) | Companion code for the Part 1 video. |
| **Makemore Part 2 notebook** | [GitHub: nn-zero-to-hero/lectures/makemore/makemore_part2_mlp.ipynb](https://github.com/karpathy/nn-zero-to-hero/blob/master/lectures/makemore/makemore_part2_mlp.ipynb) | Companion code for the Part 2 video. |
| **makemore repository** | [https://github.com/karpathy/makemore](https://github.com/karpathy/makemore) | Standalone, hackable implementation supporting bigram through transformer models. |
| **nn-zero-to-hero repository** | [https://github.com/karpathy/nn-zero-to-hero](https://github.com/karpathy/nn-zero-to-hero) | All lecture notebooks for the full Zero to Hero series. |
| **Zero to Hero course page** | [https://karpathy.ai/zero-to-hero.html](https://karpathy.ai/zero-to-hero.html) | Landing page with links to all videos in the series. |
| **LLM101n syllabus** | [https://github.com/karpathy/LLM101n](https://github.com/karpathy/LLM101n) | The original course outline this project is based on. |

### 2.2 Foundational Paper

| Resource | URL | Relevance |
|---|---|---|
| **Bengio et al. 2003 -- "A Neural Probabilistic Language Model"** (JMLR) | [https://www.jmlr.org/papers/volume3/bengio03a/bengio03a.pdf](https://www.jmlr.org/papers/volume3/bengio03a/bengio03a.pdf) | The paper that Chapter 03 / makemore Part 2 directly implements. Introduces learned word embeddings and MLP language models. |

### 2.3 Textbooks (Free Online)

| Resource | URL | Relevance |
|---|---|---|
| **Jurafsky & Martin -- "Speech and Language Processing" (3rd ed. draft)** | [https://web.stanford.edu/~jurafsky/slp3/](https://web.stanford.edu/~jurafsky/slp3/) | The standard NLP textbook. Chapter 3 covers n-gram language models, smoothing, perplexity, and evaluation in depth. |
| **Jurafsky & Martin, Chapter 3 (N-gram Language Models) -- direct PDF** | [https://web.stanford.edu/~jurafsky/slp3/3.pdf](https://web.stanford.edu/~jurafsky/slp3/3.pdf) | Direct link to the n-gram chapter. |
| **Dive into Deep Learning -- Language Models chapter** | [https://d2l.ai/chapter_recurrent-neural-networks/language-model.html](https://d2l.ai/chapter_recurrent-neural-networks/language-model.html) | Interactive textbook with code. Covers language model fundamentals with runnable examples. |

### 2.4 University Courses

| Resource | URL | Relevance |
|---|---|---|
| **Stanford CS224n: NLP with Deep Learning** | [https://web.stanford.edu/class/cs224n/](https://web.stanford.edu/class/cs224n/) | Covers language modeling, word embeddings, and neural approaches. Free lecture videos on YouTube. |
| **Lena Voita -- NLP Course: Language Modeling** | [https://lena-voita.github.io/nlp_course/language_modeling.html](https://lena-voita.github.io/nlp_course/language_modeling.html) | Excellent visual explanations of language modeling concepts, from n-grams to neural models. |

### 2.5 Supplementary Video Resources

| Resource | URL | Relevance |
|---|---|---|
| **Karpathy -- "Let's build GPT: from scratch, in code, spelled out"** (1h56m) | [https://www.youtube.com/watch?v=kCc8FmEb1nY](https://www.youtube.com/watch?v=kCc8FmEb1nY) | Builds on the language modeling foundation from makemore. Shows where bigram/MLP models lead (transformers). Not required for Ch 01/03 but provides forward context. |
| **Karpathy -- "The spelled-out intro to neural networks and backpropagation: building micrograd"** (2h25m) | [https://youtu.be/VMj-3S1tku0](https://youtu.be/VMj-3S1tku0) | Covers Chapter 02 (micrograd). Provides the backpropagation foundation needed for Chapter 03's MLP. |
| **3Blue1Brown -- Neural Networks series** | [https://www.3blue1brown.com/topics/neural-networks](https://www.3blue1brown.com/topics/neural-networks) | Beautiful visual explanations of neural networks, backpropagation, and the math behind them. Great supplementary material. |
| **3Blue1Brown -- Essence of Linear Algebra** | [https://www.3blue1brown.com/topics/linear-algebra](https://www.3blue1brown.com/topics/linear-algebra) | Visual intuition for matrix multiplication, vector spaces, and transformations -- prerequisites for understanding matmul in neural networks. |

### 2.6 Activation Function References

| Resource | URL | Relevance |
|---|---|---|
| **GELU original paper (Hendrycks & Gimpel, 2016)** | [https://arxiv.org/abs/1606.08415](https://arxiv.org/abs/1606.08415) | The paper that introduced the GELU activation function used in GPT-2 and BERT. |
| **GELU Explained (Baeldung)** | [https://www.baeldung.com/cs/gelu-activation-function](https://www.baeldung.com/cs/gelu-activation-function) | Clear walkthrough of GELU with comparisons to ReLU and other activations. |

### 2.7 Loss Function References

| Resource | URL | Relevance |
|---|---|---|
| **"Cross-Entropy, Negative Log-Likelihood, and All That Jazz"** (Towards Data Science) | [https://towardsdatascience.com/cross-entropy-negative-log-likelihood-and-all-that-jazz-47a95bd2e81/](https://towardsdatascience.com/cross-entropy-negative-log-likelihood-and-all-that-jazz-47a95bd2e81/) | Thorough explanation of the connection between cross-entropy and NLL. |
| **"Connections: Log Likelihood, Cross Entropy, KL Divergence"** (Glass Box Medicine) | [https://glassboxmedicine.com/2019/12/07/connections-log-likelihood-cross-entropy-kl-divergence-logistic-regression-and-neural-networks/](https://glassboxmedicine.com/2019/12/07/connections-log-likelihood-cross-entropy-kl-divergence-logistic-regression-and-neural-networks/) | Maps the relationships between all the related loss concepts. |

### 2.8 PyTorch Fundamentals

| Resource | URL | Relevance |
|---|---|---|
| **PyTorch Tensors Tutorial (official)** | [https://docs.pytorch.org/tutorials/beginner/basics/tensorqs_tutorial.html](https://docs.pytorch.org/tutorials/beginner/basics/tensorqs_tutorial.html) | Official beginner tutorial on tensor creation, operations, and broadcasting. |
| **PyTorch -- Learning with Examples** | [https://docs.pytorch.org/tutorials/beginner/pytorch_with_examples.html](https://docs.pytorch.org/tutorials/beginner/pytorch_with_examples.html) | Builds up from numpy to autograd to nn modules with concrete examples. |

---

## 3. Implementation References

### 3.1 Chapter 01: Bigram Model Implementation

The complete implementation lives in Karpathy's notebook:
[makemore_part1_bigrams.ipynb](https://github.com/karpathy/nn-zero-to-hero/blob/master/lectures/makemore/makemore_part1_bigrams.ipynb)

**Key implementation steps:**

1. **Load the dataset**: A file of names (e.g., `names.txt`), one per line.
2. **Build bigram counts**:
   ```python
   N = torch.zeros((27, 27), dtype=torch.int32)
   for name in names:
       chs = ['.'] + list(name) + ['.']
       for ch1, ch2 in zip(chs, chs[1:]):
           N[stoi[ch1], stoi[ch2]] += 1
   ```
3. **Normalize to probabilities**:
   ```python
   P = (N + 1).float()  # +1 for smoothing
   P = P / P.sum(dim=1, keepdim=True)
   ```
4. **Sample from the model**:
   ```python
   ix = 0  # start token
   while True:
       p = P[ix]
       ix = torch.multinomial(p, num_samples=1, replacement=True).item()
       if ix == 0:
           break
       out.append(itos[ix])
   ```
5. **Compute loss (negative log likelihood)**:
   ```python
   log_likelihood = 0.0
   n = 0
   for name in names:
       chs = ['.'] + list(name) + ['.']
       for ch1, ch2 in zip(chs, chs[1:]):
           prob = P[stoi[ch1], stoi[ch2]]
           log_likelihood += torch.log(prob)
           n += 1
   nll = -log_likelihood / n
   ```
6. **Neural network equivalent**: A single linear layer with 27 inputs and 27 outputs, trained with cross-entropy loss, converges to the same solution as counting.

### 3.2 Chapter 03: MLP Model Implementation

The complete implementation lives in Karpathy's notebook:
[makemore_part2_mlp.ipynb](https://github.com/karpathy/nn-zero-to-hero/blob/master/lectures/makemore/makemore_part2_mlp.ipynb)

**Key implementation steps:**

1. **Build the dataset with context**: Create training examples of `(context, target)` pairs where context is the previous `block_size` characters.
   ```python
   block_size = 3  # context length
   X, Y = [], []
   for name in names:
       context = [0] * block_size
       for ch in name + '.':
           ix = stoi[ch]
           X.append(context)
           Y.append(ix)
           context = context[1:] + [ix]
   ```
2. **Embedding lookup table**:
   ```python
   C = torch.randn((27, 2))  # 27 chars, 2-dim embeddings
   emb = C[X]  # shape: (N, block_size, 2)
   ```
3. **Hidden layer with activation**:
   ```python
   W1 = torch.randn((block_size * 2, 100))
   b1 = torch.randn(100)
   h = torch.tanh(emb.view(-1, block_size * 2) @ W1 + b1)
   ```
4. **Output layer and loss**:
   ```python
   W2 = torch.randn((100, 27))
   b2 = torch.randn(27)
   logits = h @ W2 + b2
   loss = F.cross_entropy(logits, Y)
   ```
5. **Training loop with mini-batches**:
   ```python
   for i in range(num_steps):
       ix = torch.randint(0, X.shape[0], (batch_size,))
       # forward pass
       emb = C[X[ix]]
       h = torch.tanh(emb.view(-1, block_size * 2) @ W1 + b1)
       logits = h @ W2 + b2
       loss = F.cross_entropy(logits, Y[ix])
       # backward pass
       for p in parameters:
           p.grad = None
       loss.backward()
       # update
       for p in parameters:
           p.data += -learning_rate * p.grad
   ```
6. **Evaluate on train/dev/test splits** to check for overfitting.

### 3.3 Standalone makemore.py

The file [makemore.py](https://github.com/karpathy/makemore/blob/master/makemore.py) in the makemore repository contains a clean, single-file implementation supporting multiple model types (bigram, MLP, CNN, RNN, GRU, transformer) with a command-line interface. This is useful as a reference for seeing all models side-by-side.

---

## 4. Learning Path

A suggested order for someone starting from zero knowledge, organized into phases.

### Phase 0: Prerequisites (1-2 weeks if needed)

Complete this phase only if you have no programming or math background. Skip items you already know.

1. **Python basics**: Variables, loops, functions, lists, dictionaries. Any introductory Python tutorial will do.
2. **Basic probability**: What a probability distribution is, conditional probability, independence. Khan Academy or any intro stats resource.
3. **3Blue1Brown -- Essence of Linear Algebra** ([link](https://www.3blue1brown.com/topics/linear-algebra)): Watch at least videos 1-4 for intuition about vectors and matrix multiplication.

### Phase 1: Bigram Language Model -- Chapter 01 (1 week)

1. **Watch**: Karpathy's makemore Part 1 ([https://youtu.be/PaCmpygFfXo](https://youtu.be/PaCmpygFfXo)). Pause and code along.
2. **Read**: Jurafsky & Martin Chapter 3, Sections 3.1-3.3 ([https://web.stanford.edu/~jurafsky/slp3/3.pdf](https://web.stanford.edu/~jurafsky/slp3/3.pdf)) for the theoretical grounding on n-gram models and evaluation.
3. **Implement from scratch**: Without looking at the notebook, try to build the bigram counting model yourself. Then compare with the notebook.
4. **Exercises**:
   - Modify the bigram model to use a different dataset (e.g., words from a dictionary instead of names).
   - Implement the neural network version of the bigram model as shown in the second half of the video.
   - Compute and compare the NLL of both approaches -- they should converge to the same value.

### Phase 2: Backpropagation Foundation -- Chapter 02 (1 week)

This is Chapter 02 in the syllabus, which sits between the two chapters covered in this document. It is essential before moving to the MLP.

1. **Watch**: Karpathy's micrograd video ([https://youtu.be/VMj-3S1tku0](https://youtu.be/VMj-3S1tku0)). Code along.
2. **Supplementary**: 3Blue1Brown's neural networks series for visual intuition ([link](https://www.3blue1brown.com/topics/neural-networks)).

### Phase 3: N-gram MLP Model -- Chapter 03 (1-2 weeks)

1. **Read the paper**: Bengio et al. 2003 ([https://www.jmlr.org/papers/volume3/bengio03a/bengio03a.pdf](https://www.jmlr.org/papers/volume3/bengio03a/bengio03a.pdf)). Focus on Sections 1-3 (introduction, the model architecture, and training). Do not worry about the speed-up tricks in later sections.
2. **Watch**: Karpathy's makemore Part 2 ([https://youtu.be/TCH_1BHY58I](https://youtu.be/TCH_1BHY58I)). Code along.
3. **Implement from scratch**: Build the MLP language model yourself. Key checkpoints:
   - Can you build the dataset with a configurable context window?
   - Can you implement the embedding lookup?
   - Can you implement the forward pass (matmul, activation, matmul, softmax)?
   - Can you compute cross-entropy loss?
   - Can you train with mini-batch gradient descent?
   - Can you evaluate on a held-out set?
4. **Experiment**:
   - Try different embedding dimensions (2, 5, 10, 20).
   - Try different hidden layer sizes (50, 100, 200).
   - Try different context lengths (block_size = 2, 3, 5, 8).
   - Replace `tanh` with GELU and compare. (In PyTorch: `torch.nn.functional.gelu`)
   - Visualize the learned 2D embeddings -- do similar characters cluster together?
5. **Optional deep dive**: Continue with makemore Parts 3-5 to learn about batch normalization, manual backpropagation, and deeper architectures (these correspond to additional depth within the same chapter territory).

### Phase 4: Looking Ahead

After completing Chapters 01-03, you will have:
- A solid understanding of language modeling as next-token prediction.
- Experience with both statistical (counting) and neural (MLP) approaches.
- Comfort with PyTorch tensors, training loops, and loss functions.
- The foundation needed for Chapter 04 (Attention) and Chapter 05 (Transformer).

The next step is Karpathy's "Let's build GPT" video ([https://www.youtube.com/watch?v=kCc8FmEb1nY](https://www.youtube.com/watch?v=kCc8FmEb1nY)), which builds directly on everything learned in these chapters and adds the attention mechanism and transformer architecture.

---

## 5. Prerequisites

### 5.1 Programming

- **Python**: Comfortable with basic Python (variables, loops, functions, lists, dictionaries, list comprehensions). No advanced Python needed.
- **NumPy** (helpful but not required): Familiarity with array operations and broadcasting helps, since PyTorch tensors follow the same conventions. Karpathy introduces tensor concepts as needed in the videos.

### 5.2 Math

- **Basic probability**: Understanding what a probability distribution is, conditional probability `P(A|B)`, and the idea that probabilities must sum to 1. That is enough for Chapter 01.
- **Basic linear algebra**: For Chapter 03, you need to understand matrix multiplication (what it means to multiply a matrix by a vector, and a matrix by a matrix). The 3Blue1Brown linear algebra series ([link](https://www.3blue1brown.com/topics/linear-algebra)) provides excellent visual intuition.
- **Basic calculus**: Understanding of derivatives (what a derivative means, chain rule). Needed for understanding backpropagation in Chapter 03. Covered thoroughly in Karpathy's micrograd video (Chapter 02).
- **Logarithms**: Understanding why `log(a * b) = log(a) + log(b)` and why we use log-probabilities. This is needed for understanding the loss function.

### 5.3 Tools

- **Python 3.x** installed.
- **PyTorch**: The only library dependency. Install via [https://pytorch.org/get-started/locally/](https://pytorch.org/get-started/locally/).
- **Jupyter Notebook or VS Code**: For running the companion notebooks.
- **A computer with a CPU is sufficient**: These models are small enough that no GPU is needed for Chapters 01-03.

### 5.4 What You Do NOT Need

- No prior machine learning experience.
- No understanding of transformers, attention, or modern LLM architectures (that comes later).
- No GPU or cloud compute.
- No knowledge of C or CUDA (that comes in Chapters 08-10).
- No NLP domain knowledge.

---

## Appendix: Full Video Series Order (Neural Networks: Zero to Hero)

For reference, here is the complete Karpathy video series that the LLM101n course draws from:

| # | Video | Duration | YouTube URL | LLM101n Chapter |
|---|---|---|---|---|
| 1 | Micrograd: backpropagation | 2h25m | [https://youtu.be/VMj-3S1tku0](https://youtu.be/VMj-3S1tku0) | Ch 02 |
| 2 | Makemore Part 1: Bigrams | 1h57m | [https://youtu.be/PaCmpygFfXo](https://youtu.be/PaCmpygFfXo) | Ch 01 |
| 3 | Makemore Part 2: MLP | 1h15m | [https://youtu.be/TCH_1BHY58I](https://youtu.be/TCH_1BHY58I) | Ch 03 |
| 4 | Makemore Part 3: Activations & BatchNorm | 1h55m | [https://youtu.be/P6sfmUTpUmc](https://youtu.be/P6sfmUTpUmc) | Ch 03 (extended) |
| 5 | Makemore Part 4: Backprop Ninja | 1h55m | [https://youtu.be/q8SA3rM6ckI](https://youtu.be/q8SA3rM6ckI) | Ch 02-03 (extended) |
| 6 | Makemore Part 5: WaveNet | 56m | [https://youtu.be/t3YJ5hKiMQ0](https://youtu.be/t3YJ5hKiMQ0) | Ch 03 (extended) |
| 7 | Let's build GPT | 1h56m | [https://www.youtube.com/watch?v=kCc8FmEb1nY](https://www.youtube.com/watch?v=kCc8FmEb1nY) | Ch 04-05 |
| 8 | Let's build the GPT Tokenizer | 2h13m | [https://youtu.be/zduSFxRajkE](https://youtu.be/zduSFxRajkE) | Ch 06 |
