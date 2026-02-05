# Chapter 07: Optimization

Research document for the LLM101n course, covering weight initialization, gradient
pathologies, optimizer algorithms, learning rate scheduling, and modern training recipes
for neural networks and large language models.

---

## Table of Contents

1. [Core Concepts](#core-concepts)
   - [Weight Initialization](#weight-initialization)
   - [Vanishing and Exploding Gradients](#vanishing-and-exploding-gradients)
   - [Stochastic Gradient Descent and Its Limitations](#stochastic-gradient-descent-and-its-limitations)
   - [Momentum](#momentum)
   - [Adam Optimizer](#adam-optimizer)
   - [AdamW: Decoupled Weight Decay](#adamw-decoupled-weight-decay)
   - [Learning Rate Schedules](#learning-rate-schedules)
   - [Gradient Clipping](#gradient-clipping)
   - [Batch Size Effects](#batch-size-effects)
   - [Modern Training Recipes](#modern-training-recipes)
2. [Key Resources](#key-resources)
3. [Implementation References](#implementation-references)
4. [Practical Tips](#practical-tips)

---

## Core Concepts

### Weight Initialization

Weight initialization determines the starting values of a neural network's parameters
before training begins. Poor initialization can make training slow, unstable, or
completely impossible. The goal is to set initial weights so that activations and
gradients flow through the network at a reasonable scale.

#### Why Initialization Matters

If weights are initialized too large, activations grow exponentially through layers
(exploding activations), leading to numerical overflow and saturated nonlinearities.
If weights are initialized too small, activations shrink toward zero through layers
(vanishing activations), causing gradients to vanish and halting learning. Both
failure modes become worse as networks get deeper.

#### Xavier/Glorot Initialization

Proposed by Xavier Glorot and Yoshua Bengio in 2010, this scheme initializes weights
from a distribution with variance scaled by the number of input and output units of
each layer:

```
Var(W) = 2 / (fan_in + fan_out)
```

For a uniform distribution, this becomes:
```
W ~ Uniform(-sqrt(6 / (fan_in + fan_out)), sqrt(6 / (fan_in + fan_out)))
```

For a normal distribution:
```
W ~ Normal(0, sqrt(2 / (fan_in + fan_out)))
```

Xavier initialization is designed for layers with symmetric activation functions
(like tanh or sigmoid) where the goal is to maintain equal variance of activations
in the forward pass and gradients in the backward pass. It was derived by analyzing
the variance propagation through linear layers and assuming activations are in the
linear regime of the nonlinearity.

**Paper**: Glorot & Bengio, "Understanding the difficulty of training deep feedforward
neural networks" (AISTATS 2010)
- https://proceedings.mlr.press/v9/glorot10a.html

#### Kaiming/He Initialization

Proposed by Kaiming He et al. in 2015, this scheme accounts for the fact that ReLU
activations zero out roughly half of the values, effectively halving the variance at
each layer. The correction is:

```
Var(W) = 2 / fan_in
```

For a normal distribution:
```
W ~ Normal(0, sqrt(2 / fan_in))
```

This is the standard initialization for networks using ReLU or Leaky ReLU activations.
Without this correction, networks deeper than roughly 30 layers struggle to train.

In PyTorch, `torch.nn.init.kaiming_normal_` and `torch.nn.init.kaiming_uniform_`
implement this scheme with options for different nonlinearities and fan-in vs fan-out
modes.

**Paper**: He et al., "Delving Deep into Rectifiers: Surpassing Human-Level Performance
on ImageNet Classification" (ICCV 2015)
- https://arxiv.org/abs/1502.01852

#### Initialization in Transformers

GPT-2 and similar models use specific initialization conventions:

- Weights are initialized from `Normal(0, 0.02)`.
- Residual path weights are scaled by `1/sqrt(N)` where N is the number of residual
  layers, to prevent the variance from growing with depth. This is implemented by
  scaling the output projection of each attention and MLP block.
- Biases are initialized to zero.
- The token and position embedding tables are initialized from `Normal(0, 0.02)`.

Karpathy covers this initialization scheme in detail in the "Let's reproduce GPT-2"
video, showing how to read these choices from the GPT-2 and GPT-3 papers and
implement them in code.

---

### Vanishing and Exploding Gradients

These are the fundamental pathologies that initialization, normalization, and careful
architecture design aim to prevent.

#### Vanishing Gradients

Gradients shrink exponentially as they propagate backward through many layers. In
a network with L layers, if each layer multiplies the gradient by a factor less
than 1, the gradient at the first layer is exponentially small. This means early
layers learn extremely slowly or not at all.

Causes:
- Saturating activation functions (sigmoid, tanh) in their flat regions
- Weight matrices with singular values less than 1
- Poor initialization that pushes activations into saturation

#### Exploding Gradients

Gradients grow exponentially as they propagate backward. This causes:
- Numerical overflow (NaN/Inf values)
- Extremely large parameter updates that destabilize training
- Loss spikes and divergence

Causes:
- Weight matrices with singular values greater than 1
- Deep networks without proper normalization
- Large learning rates combined with poor conditioning

#### Mitigations

1. **Proper initialization** (Xavier, Kaiming) to start in a good regime
2. **Residual connections** that provide gradient shortcuts through the network
3. **Layer normalization** (or batch normalization) to control activation scale
4. **Gradient clipping** as a safety net against explosion
5. **Careful choice of activation functions** (ReLU family avoids saturation
   in the positive regime)

Karpathy's "Building makemore Part 3" video provides an excellent visual walkthrough
of diagnosing these problems by plotting activation and gradient distributions
across layers during training.

---

### Stochastic Gradient Descent and Its Limitations

#### Vanilla SGD

The simplest optimization algorithm: compute the gradient of the loss with respect
to parameters on a mini-batch and step in the negative gradient direction:

```
theta = theta - lr * gradient
```

Where `lr` is the learning rate and `gradient` is the average gradient over the
mini-batch.

#### Limitations of Vanilla SGD

1. **Sensitivity to learning rate**: Too high causes divergence, too low causes
   extremely slow convergence. The optimal learning rate varies across parameters
   and during training.

2. **Isotropic updates**: Every parameter gets the same learning rate, even though
   different parameters may have very different gradient magnitudes and curvature.

3. **Oscillation in ravines**: When the loss surface has steep walls in one direction
   and a gentle slope in another (high condition number), SGD oscillates across the
   steep direction while making slow progress along the gentle slope.

4. **Saddle points**: In high-dimensional spaces, saddle points are far more common
   than local minima. SGD can get stuck near saddle points where gradients are small.

5. **Noisy gradients**: While mini-batch noise provides some regularization, it also
   means the gradient direction on any single step is a noisy estimate of the true
   gradient.

---

### Momentum

Momentum addresses SGD's oscillation problem by accumulating a running average of
past gradients. This is analogous to a ball rolling down a hill: it builds up speed
in consistent gradient directions and dampens oscillation in inconsistent directions.

#### Standard Momentum

```
v = beta * v + gradient
theta = theta - lr * v
```

Where `beta` (typically 0.9) controls how much of the history is retained. When
gradients point in the same direction across steps, the velocity builds up. When
gradients oscillate, the positive and negative contributions cancel.

#### Nesterov Momentum

A refinement where the gradient is evaluated at the "lookahead" position (where
momentum would take us), rather than the current position:

```
v = beta * v + gradient(theta - lr * beta * v)
theta = theta - lr * v
```

This provides a form of "correction" -- if momentum is taking us in the wrong
direction, we find out sooner. Nesterov momentum often converges slightly faster
than standard momentum in practice.

---

### Adam Optimizer

Adam (Adaptive Moment Estimation) combines ideas from momentum and per-parameter
adaptive learning rates. It maintains two running averages per parameter:

- **First moment (mean)**: `m = beta1 * m + (1 - beta1) * gradient`
- **Second moment (uncentered variance)**: `v = beta2 * v + (1 - beta2) * gradient^2`

These are bias-corrected (since they are initialized at zero, the early estimates
are biased toward zero):

```
m_hat = m / (1 - beta1^t)
v_hat = v / (1 - beta2^t)
```

The parameter update is:

```
theta = theta - lr * m_hat / (sqrt(v_hat) + epsilon)
```

#### Why Adam Works Well

- **Adaptive learning rates**: Parameters with large gradients get smaller effective
  learning rates (the `sqrt(v_hat)` in the denominator acts as a per-parameter
  normalizer). Parameters with small gradients get larger effective learning rates.
- **Momentum**: The first moment provides momentum, smoothing noisy gradients.
- **Bias correction**: Critical in the early steps of training to avoid taking steps
  that are too small.

#### Default Hyperparameters

The original paper suggests:
- `lr = 0.001`
- `beta1 = 0.9` (momentum coefficient)
- `beta2 = 0.999` (second moment coefficient)
- `epsilon = 1e-8` (numerical stability)

For transformer training (GPT-2/GPT-3 style), the convention is:
- `lr = 6e-4` (for 124M parameter model; scales down with model size)
- `beta1 = 0.9`
- `beta2 = 0.95` (lower than default, reducing the memory of the second moment)
- `epsilon = 1e-8`

**Paper**: Kingma & Ba, "Adam: A Method for Stochastic Optimization" (ICLR 2015)
- https://arxiv.org/abs/1412.6980

---

### AdamW: Decoupled Weight Decay

AdamW fixes a subtle but important problem with how Adam handles weight decay
(L2 regularization).

#### The Problem with L2 Regularization in Adam

In vanilla SGD, L2 regularization and weight decay are mathematically equivalent:
adding a `lambda * ||theta||^2` penalty to the loss produces a gradient term
`lambda * theta`, which is the same as directly decaying the weights by
`(1 - lr * lambda)` each step.

In Adam, this equivalence breaks. When L2 regularization is added to the loss, the
gradient term `lambda * theta` gets processed through Adam's adaptive learning rate
mechanism (divided by `sqrt(v_hat)`). This means the weight decay is scaled
differently for each parameter based on the gradient history, which is not the
intended behavior. Parameters with large gradients get less weight decay than
parameters with small gradients.

#### The AdamW Fix

AdamW "decouples" the weight decay from the gradient-based update. Instead of adding
the regularization term to the loss (where it gets processed by the adaptive learning
rate), it applies weight decay directly to the parameters after the Adam update:

```
# Standard Adam update (without L2 in the gradient)
theta = theta - lr * m_hat / (sqrt(v_hat) + epsilon)
# Then apply weight decay directly
theta = theta - lr * lambda * theta
```

Or equivalently:
```
theta = (1 - lr * lambda) * theta - lr * m_hat / (sqrt(v_hat) + epsilon)
```

#### Why This Matters in Practice

- **Better generalization**: AdamW consistently outperforms Adam with L2 on
  transformer training tasks.
- **Decoupled hyperparameters**: The optimal weight decay no longer depends on the
  learning rate, making hyperparameter tuning easier. You can change the learning
  rate without needing to re-tune weight decay.
- **Standard for LLM training**: AdamW is the default optimizer for essentially
  all modern large language model training (GPT-2, GPT-3, LLaMA, etc.).

A typical weight decay value for transformer training is `0.1`.

**Paper**: Loshchilov & Hutter, "Decoupled Weight Decay Regularization" (ICLR 2019)
- https://arxiv.org/abs/1711.05101
- Code: https://github.com/loshchil/AdamW-and-SGDW

---

### Learning Rate Schedules

The learning rate is the most important hyperparameter in neural network training.
Using a fixed learning rate throughout training is almost always suboptimal. Modern
training uses carefully designed schedules that vary the learning rate over the
course of training.

#### Warmup

The learning rate starts at zero (or a very small value) and linearly increases to
the target learning rate over a warmup period.

**Why warmup helps:**
- At the start of training, the model's parameters are randomly initialized and the
  gradients are large and noisy. A large learning rate at this point can cause the
  model to diverge or lock into a bad region of the loss landscape.
- Adam's second moment estimates (variance) are initialized to zero and need time to
  accumulate accurate statistics. During this period, the bias-corrected estimates
  can be unreliable, making large learning rates dangerous.
- Warmup gives the optimizer time to calibrate its adaptive learning rates before
  applying large updates.

**Typical warmup durations:**
- GPT-3 (124M): 375 million tokens (~700 steps at 0.5M token batch size)
- General rule of thumb: 0.1-2% of total training steps, or a few hundred to a few
  thousand steps

#### Cosine Decay

After warmup, the learning rate follows a cosine curve from the maximum learning rate
down to a minimum value:

```
lr(t) = lr_min + 0.5 * (lr_max - lr_min) * (1 + cos(pi * t / T))
```

Where `t` is the current step (after warmup) and `T` is the total number of
remaining steps.

**Why cosine decay works well:**
- It provides a smooth, gradual decrease that spends more time at intermediate
  learning rates than linear decay.
- The initial flat-ish region allows continued exploration, while the steep drop
  near the end encourages convergence to a sharp minimum.
- GPT-3 decays to 10% of the max learning rate (i.e., `lr_min = 0.1 * lr_max`).

#### The Full Schedule (Warmup + Cosine Decay)

The standard modern recipe combines these two phases:

```
if step < warmup_steps:
    lr = lr_max * step / warmup_steps
else:
    progress = (step - warmup_steps) / (total_steps - warmup_steps)
    lr = lr_min + 0.5 * (lr_max - lr_min) * (1 + cos(pi * progress))
```

#### Other Schedules

- **Linear decay**: Simpler than cosine, decays the learning rate linearly from max
  to min. Used in some BERT-style training.
- **Step decay**: Multiply the learning rate by a factor (e.g., 0.1) at fixed
  milestones. Common in computer vision but less common for LLMs.
- **Inverse square root**: `lr = lr_max / sqrt(step)`. Used in the original
  Transformer paper ("Attention Is All You Need").
- **Warmup-Stable-Decay (WSD)**: A recent schedule that holds the learning rate
  constant for most of training, then decays sharply at the end. Used in some
  modern training runs for its simplicity and effectiveness.

---

### Gradient Clipping

Gradient clipping limits the magnitude of gradients during training to prevent
exploding gradients from causing training instability.

#### Clip by Global Norm

The most common approach, and the one used in GPT-2/GPT-3 training: compute the
global L2 norm of all gradients across all parameters, and if it exceeds a threshold,
scale all gradients down proportionally:

```
global_norm = sqrt(sum(grad_i^2 for all parameters))
if global_norm > max_norm:
    scale = max_norm / global_norm
    for each parameter:
        grad = grad * scale
```

This preserves the relative direction of gradients across parameters while capping
the total step size. A common threshold is `max_norm = 1.0`.

In PyTorch:
```python
torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
```

This call goes between `loss.backward()` and `optimizer.step()`.

#### Clip by Value

An alternative that clips each gradient element independently to a range
`[-clip_value, clip_value]`. This is simpler but can change the gradient direction,
which is generally considered less desirable.

#### When Gradient Clipping Matters

- **Training stability**: Prevents occasional large gradient spikes (from bad batches
  or numerical issues) from destroying the model.
- **Deep networks**: More layers means more opportunity for gradients to compound.
- **Large learning rates**: Clipping acts as a safety net when pushing for faster
  training.
- **Diagnostic tool**: Monitoring how often clipping is triggered can indicate
  training health. If clipping is frequent, it may indicate the learning rate is
  too high or there are data quality issues.

---

### Batch Size Effects

Batch size has complex effects on training dynamics, generalization, and throughput.

#### Gradient Noise and Generalization

- **Small batches** produce noisier gradient estimates. This noise acts as implicit
  regularization, helping the model find flatter minima that generalize better to
  unseen data.
- **Large batches** produce more accurate gradient estimates. This can lead to
  convergence toward sharper minima with poorer generalization, a phenomenon known as
  the "generalization gap."
- The sharp vs. flat minima hypothesis: flat minima tend to generalize better because
  the loss surface near a flat minimum looks similar between training and test data,
  while sharp minima may only be low on the training loss surface.

#### Throughput vs. Quality Tradeoff

- **Larger batches** improve hardware utilization (especially on GPUs) by enabling
  more parallelism, increasing tokens processed per second.
- **Smaller batches** may require fewer total tokens seen to reach a given loss, but
  process tokens more slowly per wall-clock second.
- The optimal batch size balances wall-clock training time against total compute
  cost and final model quality.

#### Linear Scaling Rule

When increasing batch size by a factor k, a common heuristic is to also increase the
learning rate by a factor k (or sqrt(k)). This partially compensates for the reduced
noise in the gradient estimate. However, this rule has limits -- very large batch
sizes still tend to generalize worse even with adjusted learning rates.

#### Batch Size in LLM Training

GPT-3 training uses batch size scheduling: starting with a small batch size (32k
tokens) and gradually increasing to the full batch size (0.5M tokens per step for
the 175B model). This provides high gradient noise early in training (for
exploration) and low noise later (for precise convergence).

**Reference**: Keskar et al., "On Large-Batch Training for Deep Learning:
Generalization Gap and Sharp Minima" (ICLR 2017)
- https://arxiv.org/abs/1609.04836

---

### Modern Training Recipes

The following summarizes the standard recipe used for training GPT-2/GPT-3 class
models, as demonstrated in Karpathy's "Let's reproduce GPT-2" video and the
associated nanoGPT codebase.

#### Optimizer Configuration

- **Optimizer**: AdamW
- **Learning rate**: 6e-4 (for 124M params; generally decreases for larger models)
- **Betas**: (0.9, 0.95)
- **Epsilon**: 1e-8
- **Weight decay**: 0.1 (applied only to weight matrices, NOT to biases, layer norm
  parameters, or embedding tables)

#### Learning Rate Schedule

- **Warmup**: Linear warmup over ~375M tokens (700 steps at 0.5M token batch size)
- **Decay**: Cosine decay to 10% of max learning rate
- **Total training**: Determined by compute budget and scaling laws

#### Gradient Clipping

- **Max gradient norm**: 1.0 (global L2 norm)

#### Weight Initialization

- All weights: `Normal(0, 0.02)`
- Residual projections: scaled by `1/sqrt(2*N)` where N is the number of layers
- Biases: zero

#### Parameter Groups

A key detail: not all parameters should be treated the same by the optimizer.
Typically:
- **2D weight matrices** (linear layers, embedding): get weight decay (0.1)
- **1D parameters** (biases, layer norm scales/shifts): no weight decay (0.0)

This is because weight decay on bias terms and normalization parameters provides no
regularization benefit and can hurt training.

#### Batch Size and Sequence Length

- **Sequence length**: 1024 tokens (GPT-2) or 2048 tokens (GPT-3)
- **Batch size**: Gradually increased during training (GPT-3) or fixed
- **Gradient accumulation**: Used to simulate larger batch sizes when GPU memory is
  limited

#### Scaling Laws (Chinchilla)

The Chinchilla paper established that for compute-optimal training, model size and
dataset size should be scaled equally: for every doubling of model parameters, the
number of training tokens should also double. This means many earlier LLMs were
undertrained relative to their size.

**Paper**: Hoffmann et al., "Training Compute-Optimal Large Language Models"
(NeurIPS 2022)
- https://arxiv.org/abs/2203.15556

---

## Key Resources

### Video Lectures

#### Andrej Karpathy - "Let's reproduce GPT-2 (124M)"
A comprehensive 4-hour video covering the full pipeline from building the GPT-2
network architecture to optimizing training speed and setting up hyperparameters.
The optimization section covers initialization following the GPT-2/GPT-3 papers,
AdamW configuration, learning rate scheduling with warmup and cosine decay, gradient
clipping, and weight decay parameter groups. This is the single most relevant
resource for Chapter 07.
- https://www.youtube.com/watch?v=l8pRSuU81PU

#### Andrej Karpathy - "Building makemore Part 3: Activations & Gradients, BatchNorm"
Covers the internals of MLPs with multiple layers, diagnosing vanishing/exploding
gradients by plotting activation and gradient statistics, and introduces batch
normalization. Provides visual intuition for why initialization matters.
- https://www.youtube.com/watch?v=P6sfmUTpUmc

#### Andrej Karpathy - "Building makemore Part 2: MLP"
Introduces machine learning fundamentals including model training, learning rate
tuning, hyperparameter selection, train/dev/test splits, and overfitting/
underfitting. Builds the foundation for understanding optimization.
- https://www.youtube.com/watch?v=TCH_1BHY58I

#### Andrej Karpathy - Neural Networks: Zero to Hero (Full Playlist)
The complete series providing the foundation for all topics in LLM101n.
- https://karpathy.ai/zero-to-hero.html
- Videos in the series:
  1. Micrograd (backpropagation): https://youtu.be/VMj-3S1tku0
  2. Makemore Part 1 (bigrams): https://youtu.be/PaCmpygFfXo
  3. Makemore Part 2 (MLP): https://youtu.be/TCH_1BHY58I
  4. Makemore Part 3 (activations, BatchNorm): https://youtu.be/P6sfmUTpUmc
  5. Makemore Part 4 (backprop ninja): https://youtu.be/q8SA3rM6ckI
  6. Makemore Part 5 (WaveNet): https://youtu.be/t3YJ5hKiMQ0
  7. Let's build GPT: https://www.youtube.com/watch?v=kCc8FmEb1nY
  8. GPT Tokenizer: https://youtu.be/zduSFxRajkE

### Papers

#### Adam: A Method for Stochastic Optimization
Kingma & Ba, ICLR 2015. The foundational paper introducing the Adam optimizer.
Derives the algorithm from first principles, provides convergence analysis, and
establishes the default hyperparameters still used today.
- https://arxiv.org/abs/1412.6980

#### Decoupled Weight Decay Regularization (AdamW)
Loshchilov & Hutter, ICLR 2019. Shows that L2 regularization and weight decay are
not equivalent in adaptive optimizers, and proposes AdamW as the fix. Essential
reading for understanding why AdamW is the standard for transformer training.
- https://arxiv.org/abs/1711.05101
- Code: https://github.com/loshchil/AdamW-and-SGDW

#### Understanding the difficulty of training deep feedforward neural networks
Glorot & Bengio, AISTATS 2010. Introduces Xavier/Glorot initialization. Analyzes
why deep networks are hard to train and proposes the normalized initialization
scheme.
- https://proceedings.mlr.press/v9/glorot10a.html

#### Delving Deep into Rectifiers
He et al., ICCV 2015. Introduces Kaiming/He initialization specifically designed
for ReLU networks. Also introduces PReLU (Parametric ReLU).
- https://arxiv.org/abs/1502.01852

#### Training Compute-Optimal Large Language Models (Chinchilla)
Hoffmann et al., NeurIPS 2022. Establishes scaling laws for optimally allocating
compute between model size and training data size. Showed that most LLMs were
undertrained relative to their parameter count.
- https://arxiv.org/abs/2203.15556

#### On Large-Batch Training for Deep Learning: Generalization Gap and Sharp Minima
Keskar et al., ICLR 2017. Provides theoretical and empirical analysis of why large
batch sizes lead to worse generalization, introducing the sharp vs. flat minima
framework.
- https://arxiv.org/abs/1609.04836

### Blog Posts and Course Notes

#### Sebastian Ruder - "An overview of gradient descent optimization algorithms"
A comprehensive survey of optimization algorithms from vanilla SGD through Adam and
beyond. Covers momentum, Adagrad, RMSProp, Adadelta, Adam, and their variants.
Available as both a blog post and an arXiv paper. Excellent reference for
understanding the evolution of optimizers.
- Blog: https://www.ruder.io/optimizing-gradient-descent/
- Paper: https://arxiv.org/abs/1609.04747

#### Andrej Karpathy - "A Recipe for Training Neural Networks"
A practical guide to the process of training neural networks, focusing on common
mistakes and a systematic debugging workflow. Emphasizes that "neural net training
is a leaky abstraction" and provides a step-by-step recipe for moving from a broken
model to a working one.
- https://karpathy.github.io/2019/04/25/recipe/

#### Stanford CS231n - Optimization Notes
Lecture notes covering gradient descent fundamentals, mini-batch SGD, momentum,
learning rate selection, and practical tips. Part of the broader CS231n course on
Convolutional Neural Networks for Visual Recognition.
- Optimization 1 (gradient computation): https://cs231n.github.io/optimization-1/
- Optimization 2 (backpropagation): https://cs231n.github.io/optimization-2/
- Neural Networks (training tips): https://cs231n.github.io/neural-networks-3/

### Code Repositories

#### nanoGPT
Karpathy's minimal GPT training codebase (~750 lines). The `train.py` file
demonstrates all the optimization choices discussed above: AdamW with parameter
groups, cosine learning rate schedule with warmup, gradient clipping, and proper
initialization. The cleanest reference implementation for understanding the full
training loop.
- https://github.com/karpathy/nanoGPT
- Training script: https://github.com/karpathy/nanoGPT/blob/master/train.py
- Model (with initialization): https://github.com/karpathy/nanoGPT/blob/master/model.py

#### llm.c
Karpathy's C/CUDA implementation of GPT-2 training. Demonstrates the same
optimization techniques at a lower level of abstraction.
- https://github.com/karpathy/llm.c

---

## Implementation References

### PyTorch AdamW

The standard implementation used for transformer training:

```python
optimizer = torch.optim.AdamW(
    model.parameters(),
    lr=6e-4,
    betas=(0.9, 0.95),
    eps=1e-8,
    weight_decay=0.1,
)
```

**Documentation**: https://docs.pytorch.org/docs/stable/generated/torch.optim.AdamW.html

#### Parameter Groups with Differential Weight Decay

A critical implementation detail: separate parameters into groups with and without
weight decay. This pattern comes directly from nanoGPT:

```python
# Separate parameters into those that should and shouldn't get weight decay
decay_params = [p for n, p in model.named_parameters()
                if p.dim() >= 2]  # weight matrices
nodecay_params = [p for n, p in model.named_parameters()
                  if p.dim() < 2]   # biases, layernorm

optim_groups = [
    {'params': decay_params, 'weight_decay': 0.1},
    {'params': nodecay_params, 'weight_decay': 0.0},
]
optimizer = torch.optim.AdamW(optim_groups, lr=6e-4, betas=(0.9, 0.95))
```

### Learning Rate Schedulers

#### PyTorch Built-in Schedulers

```python
# Cosine annealing (without warmup)
scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
    optimizer,
    T_max=total_steps,
    eta_min=lr_min,
)
```

**Documentation**: https://docs.pytorch.org/docs/stable/generated/torch.optim.lr_scheduler.CosineAnnealingLR.html

Full optimizer documentation with all available schedulers:
https://docs.pytorch.org/docs/stable/optim.html

#### Custom Warmup + Cosine Decay (from nanoGPT)

PyTorch does not have a single built-in scheduler for warmup + cosine decay, so it
is common to implement this manually. The pattern from nanoGPT:

```python
def get_lr(step, warmup_steps, total_steps, lr_max, lr_min):
    # Linear warmup
    if step < warmup_steps:
        return lr_max * step / warmup_steps
    # Cosine decay
    if step > total_steps:
        return lr_min
    decay_ratio = (step - warmup_steps) / (total_steps - warmup_steps)
    coeff = 0.5 * (1.0 + math.cos(math.pi * decay_ratio))
    return lr_min + coeff * (lr_max - lr_min)
```

Usage in the training loop:

```python
for step in range(total_steps):
    lr = get_lr(step, warmup_steps=700, total_steps=total_steps,
                lr_max=6e-4, lr_min=6e-5)
    for param_group in optimizer.param_groups:
        param_group['lr'] = lr
    # ... forward, backward, optimizer.step()
```

### Gradient Clipping

```python
loss.backward()
torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
optimizer.step()
```

**Documentation**: https://docs.pytorch.org/docs/stable/generated/torch.nn.utils.clip_grad_norm_.html

### Weight Initialization

```python
# Xavier/Glorot initialization
torch.nn.init.xavier_uniform_(layer.weight)
torch.nn.init.xavier_normal_(layer.weight)

# Kaiming/He initialization
torch.nn.init.kaiming_uniform_(layer.weight, nonlinearity='relu')
torch.nn.init.kaiming_normal_(layer.weight, nonlinearity='relu')

# GPT-2 style initialization
def _init_weights(self, module):
    if isinstance(module, nn.Linear):
        torch.nn.init.normal_(module.weight, mean=0.0, std=0.02)
        if module.bias is not None:
            torch.nn.init.zeros_(module.bias)
    elif isinstance(module, nn.Embedding):
        torch.nn.init.normal_(module.weight, mean=0.0, std=0.02)
```

### Practical Hyperparameter Choices

Summary of well-tested defaults for GPT-2 (124M) scale training:

| Hyperparameter         | Value            | Notes                              |
|------------------------|------------------|------------------------------------|
| Optimizer              | AdamW            | Standard for all transformer work  |
| Learning rate (max)    | 6e-4             | Scale down for larger models       |
| Learning rate (min)    | 6e-5             | 10% of max                         |
| Beta1                  | 0.9              | Momentum coefficient               |
| Beta2                  | 0.95             | Lower than Adam default of 0.999   |
| Epsilon                | 1e-8             | Numerical stability                |
| Weight decay           | 0.1              | Only on 2D weight matrices         |
| Warmup steps           | 700              | ~375M tokens at 0.5M batch         |
| LR schedule            | Cosine decay     | After warmup                       |
| Gradient clip norm     | 1.0              | Global L2 norm                     |
| Batch size (tokens)    | 0.5M             | Via gradient accumulation if needed |
| Sequence length        | 1024             | GPT-2 context window               |
| Init std               | 0.02             | For all weights                    |
| Residual init scale    | 1/sqrt(2*N)      | N = number of layers               |

---

## Practical Tips

### Common Optimization Mistakes

1. **Not separating parameter groups for weight decay.** Applying weight decay to
   biases, layer norm parameters, and embeddings is a common mistake. These
   parameters should have weight_decay=0. This will not cause a visible error but
   silently hurts model quality.

2. **Forgetting learning rate warmup.** Starting training at the full learning rate
   with Adam can cause early divergence or convergence to a bad solution. The
   optimizer's moment estimates are unreliable in the first few hundred steps.

3. **Using Adam's default beta2=0.999 for transformers.** The lower value of 0.95
   is standard for LLM training. The default of 0.999 keeps too long a memory of
   past gradient variances, making the optimizer slow to adapt.

4. **Not clipping gradients.** Even if training appears stable, rare gradient spikes
   can cause sudden loss increases. Gradient clipping is cheap insurance.

5. **Incorrect learning rate schedule implementation.** Off-by-one errors in warmup
   or decay calculations are surprisingly common. Always plot the learning rate
   schedule before training to verify it looks correct.

6. **Treating optimization hyperparameters as independent.** Learning rate, batch
   size, warmup duration, and weight decay interact with each other. Changing one
   often requires adjusting others.

7. **Not monitoring gradient norms.** Logging the gradient norm at each step is one
   of the most valuable diagnostics. Sudden spikes indicate instability; gradual
   growth may indicate the learning rate needs to decrease.

8. **Using the same learning rate for all model sizes.** Larger models generally
   need smaller learning rates. The GPT-3 paper provides learning rates for
   different model sizes as a reference.

### Debugging Strategies

#### Start with a Known-Good Configuration

Begin with exactly the hyperparameters from a published result (GPT-2, GPT-3,
nanoGPT) before making changes. Verify you can reproduce the expected loss curve
before experimenting.

#### Overfit a Single Batch First

Before training on the full dataset, verify the model can memorize a single batch
(drive the loss to near zero). If it cannot, there is a bug in the model or training
loop, not a hyperparameter issue. This is emphasized in Karpathy's "Recipe for
Training Neural Networks."

#### Monitor These Metrics

- **Training loss**: Should decrease smoothly after warmup. Sudden spikes indicate
  instability.
- **Validation loss**: Divergence from training loss indicates overfitting.
- **Gradient norm**: Should be relatively stable. Log both before and after clipping.
- **Learning rate**: Plot the actual schedule to verify correctness.
- **Activation statistics**: Mean and variance of activations at each layer should
  be reasonably stable (not growing or shrinking with depth).
- **Parameter norms**: Should grow slowly and steadily, not spike.

#### Systematic Debugging Order

Following Karpathy's recipe:

1. **Get the model to run** without crashing (fix shape mismatches, NaNs, etc.)
2. **Overfit a single batch** to verify the model has sufficient capacity
3. **Overfit a small dataset** to verify the training loop works end-to-end
4. **Add regularization** (weight decay, dropout) and tune to close the
   train-validation gap
5. **Scale up** to the full dataset and adjust batch size / learning rate accordingly
6. **Tune hyperparameters** only after everything else is working

#### When Training Diverges

If loss suddenly spikes or goes to NaN:
- Reduce the learning rate (try 3-10x smaller)
- Increase warmup duration
- Check for data issues (corrupted samples, extreme outlier values)
- Verify gradient clipping is active and set to a reasonable value
- Check if any layer's activations are growing unboundedly (initialization issue)
- Try reducing beta2 in Adam (shorter memory for gradient variance)

#### Learning Rate Finder

A practical technique: train for a few hundred steps while exponentially increasing
the learning rate from a very small value (1e-7) to a large value (1.0). Plot loss
vs. learning rate. The optimal learning rate is typically just before the point where
the loss starts increasing sharply. This gives a quick estimate before committing to
a full training run.

---

## Summary

The optimization chapter sits at the intersection of theory and engineering. The core
insight is that training a neural network well requires careful coordination of many
moving parts: initialization sets the starting conditions, the optimizer determines
how to use gradient information, the learning rate schedule controls the pace of
learning, and gradient clipping provides stability guarantees. Each of these choices
has a principled motivation (from the papers) and a practical default (from the
training recipes of GPT-2, GPT-3, and nanoGPT).

The recommended learning path for this chapter:

1. Watch Karpathy's makemore Part 3 to build intuition about gradient flow
2. Read Ruder's optimization overview for the conceptual landscape
3. Read the Adam and AdamW papers for the algorithmic details
4. Watch Karpathy's "Let's reproduce GPT-2" for the complete practical recipe
5. Study nanoGPT's `train.py` and `model.py` for reference implementations
6. Read Karpathy's "Recipe for Training Neural Networks" for debugging methodology
