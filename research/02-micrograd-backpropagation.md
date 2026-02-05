# Chapter 02: Micrograd / Backpropagation

> Research document for LLM101n community course reconstruction

## Overview

Chapter 02 of LLM101n covers the foundations of machine learning and neural network training through the lens of **micrograd**, Andrej Karpathy's minimal autograd engine. The chapter introduces backpropagation -- the algorithm that makes neural network training possible -- by building it from scratch in roughly 100 lines of Python. This is the conceptual backbone of everything that follows in the course: every modern LLM trains via gradient-based optimization, and this chapter demystifies exactly how that works.

---

## 1. Core Concepts

### 1.1 Machine Learning as Function Approximation

At its core, machine learning is the process of finding a function `f(x) -> y` that maps inputs to desired outputs. Instead of hand-coding rules, we define a parameterized function (a model) and use data to adjust its parameters so it produces correct outputs. The key insight: we do not program the solution; we program the *search* for the solution.

### 1.2 Neural Networks as Computational Graphs

A neural network is a specific family of parameterized functions organized as a directed acyclic graph (DAG) of mathematical operations. Each node in the graph holds a value and each edge represents a dependency. The graph has:

- **Leaf nodes**: inputs and parameters (weights, biases)
- **Interior nodes**: intermediate computations (additions, multiplications, activations)
- **Root node**: the final output (typically a loss value)

This graph structure is what makes automatic differentiation possible.

### 1.3 The Forward Pass

The forward pass evaluates the computational graph from leaves to root. Given inputs and current parameter values, each node computes its output from its inputs, propagating values through the network until we arrive at a prediction and ultimately a loss value.

```
input -> [linear transform] -> [activation] -> [linear transform] -> output -> loss
```

### 1.4 Loss Functions

A loss function quantifies how wrong the model's predictions are. It produces a single scalar value that we want to minimize. Common examples:

- **Mean Squared Error (MSE)**: `L = (1/n) * sum((y_pred - y_true)^2)` -- used for regression
- **Cross-Entropy Loss**: used for classification
- **SVM / Max-Margin Loss (Hinge Loss)**: `L = max(0, 1 - y * y_pred)` -- used in micrograd's demo

The loss is the root of the computational graph. Everything in backpropagation flows backward from it.

### 1.5 Backpropagation (The Chain Rule)

Backpropagation is the algorithm for computing the gradient of the loss with respect to every parameter in the network. It works by applying the **chain rule of calculus** recursively, propagating gradients from the loss backward through the computational graph.

The key idea: every node computes a **local gradient** (the derivative of its output with respect to its inputs), and the chain rule combines these local gradients with the upstream gradient (from the loss) to produce each parameter's gradient.

```
dL/dw = dL/dout * dout/dw    (chain rule)
```

Backpropagation is efficient because it computes all gradients in a single backward pass through the graph (linear in the number of operations), rather than requiring a separate forward pass per parameter.

### 1.6 Gradient Descent

Once we have gradients, we update parameters to reduce the loss:

```
w = w - learning_rate * dL/dw
```

This is **stochastic gradient descent (SGD)**. The learning rate controls step size. The process repeats: forward pass, compute loss, backward pass, update parameters. Each iteration nudges the model toward better predictions.

### 1.7 Autograd Engines

An autograd (automatic gradient) engine automates backpropagation. Instead of manually deriving and coding gradient formulas, the engine:

1. Records operations as they happen during the forward pass (building a computational graph)
2. Traverses the graph in reverse topological order during the backward pass
3. Applies the chain rule at each node to accumulate gradients

This is **reverse-mode automatic differentiation** -- the same algorithm used by PyTorch, TensorFlow, JAX, and every modern deep learning framework.

### 1.8 The Micrograd Concept

Micrograd is Karpathy's ~100-line Python implementation of a scalar-valued autograd engine. It operates on individual scalar `Value` objects rather than tensors, making every operation explicit and inspectable. It is intentionally inefficient (no vectorization, no GPU support) but pedagogically perfect: it implements the exact same algorithm that PyTorch uses internally, just without the performance optimizations.

The entire library consists of two files:
- `engine.py`: The `Value` class with automatic differentiation (~100 lines)
- `nn.py`: `Neuron`, `Layer`, and `MLP` classes built on top of `Value` (~50 lines)

---

## 2. Key Resources

### 2.1 Primary Video Lecture

| Resource | URL |
|----------|-----|
| **"The spelled-out intro to neural networks and backpropagation: building micrograd"** (Andrej Karpathy, ~2.5 hours) | [https://www.youtube.com/watch?v=VMj-3S1tku0](https://www.youtube.com/watch?v=VMj-3S1tku0) |

This is the primary resource for Chapter 02. Karpathy builds micrograd from scratch, starting with derivatives of simple expressions, building up to a full neural network, and training it on a binary classification task. He assumes only basic Python and vague high-school calculus.

**Video coverage**:
- Derivatives and the definition of a derivative
- Building the `Value` class with operator overloading
- Visualizing computational graphs with graphviz
- Manual backpropagation through a small graph
- Implementing automatic backpropagation via topological sort
- Building neurons, layers, and an MLP on top of `Value`
- Training loop: forward pass, loss computation, backward pass, gradient descent
- Comparison with PyTorch to verify correctness

### 2.2 Code Repositories

| Resource | URL |
|----------|-----|
| **micrograd** -- the autograd engine | [https://github.com/karpathy/micrograd](https://github.com/karpathy/micrograd) |
| **nn-zero-to-hero** -- lecture notebooks and exercises | [https://github.com/karpathy/nn-zero-to-hero](https://github.com/karpathy/nn-zero-to-hero) |
| Lecture notebook (first half) | [https://github.com/karpathy/nn-zero-to-hero/blob/master/lectures/micrograd/micrograd_lecture_first_half_roughly.ipynb](https://github.com/karpathy/nn-zero-to-hero/blob/master/lectures/micrograd/micrograd_lecture_first_half_roughly.ipynb) |
| micrograd demo notebook | [https://github.com/karpathy/micrograd/blob/master/demo.ipynb](https://github.com/karpathy/micrograd/blob/master/demo.ipynb) |

### 2.3 Foundational Paper

| Resource | URL |
|----------|-----|
| **"Learning representations by back-propagating errors"** -- Rumelhart, Hinton, Williams (1986), Nature 323, pp. 533-536 | [https://www.nature.com/articles/323533a0](https://www.nature.com/articles/323533a0) |
| Free PDF copy | [https://gwern.net/doc/ai/nn/1986-rumelhart-2.pdf](https://gwern.net/doc/ai/nn/1986-rumelhart-2.pdf) |
| Semantic Scholar entry | [https://www.semanticscholar.org/paper/Learning-representations-by-back-propagating-errors-Rumelhart-Hinton/052b1d8ce63b07fec3de9dbb583772d860b7c769](https://www.semanticscholar.org/paper/Learning-representations-by-back-propagating-errors-Rumelhart-Hinton/052b1d8ce63b07fec3de9dbb583772d860b7c769) |

This is the landmark paper that popularized backpropagation for training neural networks with hidden layers. It demonstrated that gradient descent via the chain rule could learn useful internal representations -- a result that was not obvious at the time and that launched the connectionist revolution.

### 2.4 3Blue1Brown Neural Network Series

Grant Sanderson's visual explanations are some of the best supplementary material for building geometric intuition about these concepts.

| Video | URL |
|-------|-----|
| **Ch 1: "But what is a neural network?"** | [https://www.youtube.com/watch?v=aircAruvnKk](https://www.youtube.com/watch?v=aircAruvnKk) |
| **Ch 2: "Gradient descent, how neural networks learn"** | [https://www.youtube.com/watch?v=IHZwWFHWa-w](https://www.youtube.com/watch?v=IHZwWFHWa-w) |
| **Ch 3: "What is backpropagation really doing?"** | [https://www.youtube.com/watch?v=Ilg3gGewQ5U](https://www.youtube.com/watch?v=Ilg3gGewQ5U) |
| **Ch 4: "Backpropagation calculus"** | [https://www.youtube.com/watch?v=tIeHLnjs5U8](https://www.youtube.com/watch?v=tIeHLnjs5U8) |
| Series topic page | [https://www.3blue1brown.com/topics/neural-networks](https://www.3blue1brown.com/topics/neural-networks) |

### 2.5 Textbook References

| Resource | URL |
|----------|-----|
| **Deep Learning** (Goodfellow, Bengio, Courville) -- Ch. 6: Deep Feedforward Networks, Ch. 6.5: Back-Propagation | [https://www.deeplearningbook.org/contents/mlp.html](https://www.deeplearningbook.org/contents/mlp.html) |
| Deep Learning book home (free HTML version) | [https://www.deeplearningbook.org/](https://www.deeplearningbook.org/) |

Chapter 6.5 of the Deep Learning book provides the formal mathematical treatment of backpropagation, including computational graph formalism, the chain rule applied to graphs, and the relationship between forward-mode and reverse-mode differentiation.

### 2.6 Stanford CS231n Course Notes

| Resource | URL |
|----------|-----|
| **"Backpropagation, Intuitions"** -- CS231n lecture notes | [https://cs231n.github.io/optimization-2/](https://cs231n.github.io/optimization-2/) |

These notes (originally written by Karpathy himself during his Stanford PhD) provide an excellent treatment of backpropagation as a local, gate-by-gate process. Key concepts covered: patterns in gradient flow (add gate distributes, max gate routes, multiply gate swaps), staged computation, and practical advice for implementing backprop.

### 2.7 PyTorch Autograd Documentation

| Resource | URL |
|----------|-----|
| **"Automatic Differentiation with torch.autograd"** -- PyTorch tutorial | [https://docs.pytorch.org/tutorials/beginner/basics/autogradqs_tutorial.html](https://docs.pytorch.org/tutorials/beginner/basics/autogradqs_tutorial.html) |
| **"A Gentle Introduction to torch.autograd"** | [https://docs.pytorch.org/tutorials/beginner/blitz/autograd_tutorial.html](https://docs.pytorch.org/tutorials/beginner/blitz/autograd_tutorial.html) |
| **torch.autograd API reference** | [https://docs.pytorch.org/docs/stable/autograd.html](https://docs.pytorch.org/docs/stable/autograd.html) |

### 2.8 Karpathy's Course Landing Page

| Resource | URL |
|----------|-----|
| **"Neural Networks: Zero to Hero"** course page | [https://karpathy.ai/zero-to-hero.html](https://karpathy.ai/zero-to-hero.html) |
| **LLM101n course outline** | [https://github.com/karpathy/LLM101n](https://github.com/karpathy/LLM101n) |

---

## 3. Implementation Reference

### 3.1 The Value Class (engine.py)

The `Value` class is the heart of micrograd. It wraps a single Python float and tracks the computational graph as operations are performed on it.

```python
class Value:
    """Stores a single scalar value and its gradient."""

    def __init__(self, data, _children=(), _op=''):
        self.data = data          # the scalar value
        self.grad = 0             # derivative of loss w.r.t. this value
        self._backward = lambda: None  # function to compute local gradients
        self._prev = set(_children)    # parent nodes in the graph
        self._op = _op                 # the operation that produced this node
```

**Key attributes**:
- `data`: The actual scalar value (a Python float)
- `grad`: Accumulated gradient of the final loss with respect to this value (initialized to 0)
- `_backward`: A closure that computes this node's contribution to its parents' gradients
- `_prev`: Set of child `Value` objects (inputs to the operation that created this node)
- `_op`: String label of the operation ('+', '*', 'ReLU', etc.) for visualization

### 3.2 Forward Operations with Gradient Closures

Each arithmetic operation creates a new `Value` and attaches a `_backward` closure that implements the chain rule for that specific operation.

**Addition**:
```python
def __add__(self, other):
    other = other if isinstance(other, Value) else Value(other)
    out = Value(self.data + other.data, (self, other), '+')

    def _backward():
        self.grad += out.grad     # d(a+b)/da = 1, so gradient passes through
        other.grad += out.grad    # d(a+b)/db = 1, so gradient passes through
    out._backward = _backward
    return out
```

**Multiplication**:
```python
def __mul__(self, other):
    other = other if isinstance(other, Value) else Value(other)
    out = Value(self.data * other.data, (self, other), '*')

    def _backward():
        self.grad += other.data * out.grad   # d(a*b)/da = b
        other.grad += self.data * out.grad   # d(a*b)/db = a
    out._backward = _backward
    return out
```

**Power**:
```python
def __pow__(self, other):
    assert isinstance(other, (int, float))
    out = Value(self.data**other, (self,), f'**{other}')

    def _backward():
        self.grad += (other * self.data**(other-1)) * out.grad  # d(a^n)/da = n*a^(n-1)
    out._backward = _backward
    return out
```

**ReLU activation**:
```python
def relu(self):
    out = Value(0 if self.data < 0 else self.data, (self,), 'ReLU')

    def _backward():
        self.grad += (out.data > 0) * out.grad  # gradient is 1 if input > 0, else 0
    out._backward = _backward
    return out
```

Critical detail: gradients use `+=` (accumulate) rather than `=` (assign). This handles the case where a value is used in multiple downstream operations -- its gradient is the sum of all paths.

### 3.3 The backward() Method

The `backward()` method performs the actual backpropagation. It consists of two steps:

1. **Topological sort**: Order all nodes so that every node comes after its dependencies
2. **Reverse traversal**: Walk backward through the sorted list, calling each node's `_backward` closure

```python
def backward(self):
    # Build topological ordering
    topo = []
    visited = set()
    def build_topo(v):
        if v not in visited:
            visited.add(v)
            for child in v._prev:
                build_topo(child)
            topo.append(v)
    build_topo(self)

    # Set the gradient of the output (loss) to 1.0
    self.grad = 1
    # Apply chain rule in reverse topological order
    for v in reversed(topo):
        v._backward()
```

The topological sort ensures we process nodes in the correct order: a node's gradient must be fully accumulated before it propagates gradients to its children.

### 3.4 The Neural Network Layer (nn.py)

Built on top of the `Value` class, micrograd implements a minimal neural network library:

```python
class Neuron(Module):
    def __init__(self, nin, nonlin=True):
        self.w = [Value(random.uniform(-1, 1)) for _ in range(nin)]
        self.b = Value(0)
        self.nonlin = nonlin

    def __call__(self, x):
        act = sum((wi*xi for wi, xi in zip(self.w, x)), self.b)
        return act.relu() if self.nonlin else act

    def parameters(self):
        return self.w + [self.b]

class Layer(Module):
    def __init__(self, nin, nout, **kwargs):
        self.neurons = [Neuron(nin, **kwargs) for _ in range(nout)]

    def __call__(self, x):
        out = [n(x) for n in self.neurons]
        return out[0] if len(out) == 1 else out

class MLP(Module):
    def __init__(self, nin, nouts):
        sz = [nin] + nouts
        self.layers = [Layer(sz[i], sz[i+1], nonlin=i!=len(nouts)-1)
                       for i in range(len(nouts))]

    def __call__(self, x):
        for layer in self.layers:
            x = layer(x)
        return x
```

A `Module` base class provides `zero_grad()` (resets all gradients to 0) and `parameters()` (collects all trainable `Value` objects).

### 3.5 How Micrograd Maps to PyTorch

| Micrograd | PyTorch | Notes |
|-----------|---------|-------|
| `Value(data)` | `torch.tensor(data, requires_grad=True)` | Scalar vs. n-dimensional tensor |
| `value.data` | `tensor.data` or `tensor.item()` | Access raw numerical value |
| `value.grad` | `tensor.grad` | Gradient after backward pass |
| `value.backward()` | `tensor.backward()` | Trigger backpropagation |
| `value._prev` | Internal DAG in autograd | Tracks computational graph |
| `value._backward` | `grad_fn` on tensors | Local gradient computation |
| `Neuron`, `Layer`, `MLP` | `nn.Linear`, `nn.ReLU`, `nn.Sequential` | Network building blocks |
| `module.parameters()` | `module.parameters()` | Collect trainable parameters |
| `module.zero_grad()` | `optimizer.zero_grad()` | Reset gradients before backward |
| Manual SGD loop | `torch.optim.SGD` | Parameter update step |

The conceptual mapping is direct. PyTorch differs by (a) operating on tensors rather than scalars for efficiency, (b) providing GPU acceleration, (c) offering a richer library of operations and optimizers, and (d) handling memory management for the computational graph. But the core algorithm -- build a DAG during the forward pass, then traverse it in reverse to compute gradients -- is identical.

---

## 4. Mathematical Foundations

### 4.1 Derivatives and Partial Derivatives

A derivative measures the rate of change of a function's output with respect to a small change in its input:

```
f'(x) = lim(h->0) [f(x+h) - f(x)] / h
```

For functions of multiple variables, we take **partial derivatives** -- the derivative with respect to one variable while holding all others constant:

```
df/dx_i = lim(h->0) [f(x_1, ..., x_i + h, ..., x_n) - f(x_1, ..., x_i, ..., x_n)] / h
```

The **gradient** is the vector of all partial derivatives: `grad(f) = [df/dx_1, df/dx_2, ..., df/dx_n]`. It points in the direction of steepest increase.

### 4.2 The Chain Rule

The chain rule is the single most important mathematical concept for backpropagation. For a composition of functions:

```
If y = f(g(x)), then dy/dx = dy/dg * dg/dx
```

For the multivariate case (which arises in neural networks):

```
If L = L(y_1, y_2, ..., y_m) and each y_j = y_j(x_1, x_2, ..., x_n), then:

dL/dx_i = sum_j (dL/dy_j * dy_j/dx_i)
```

This is what enables backpropagation: each node only needs to know its local derivative and multiply it by the upstream gradient.

### 4.3 Computational Graphs and Automatic Differentiation

A computational graph decomposes a complex function into a sequence of elementary operations. Each operation has a known, simple derivative. The chain rule then composes these simple derivatives to get the derivative of the whole function.

**Example**: Computing the gradient of `L = (a * b + c)^2`

Forward pass (building the graph):
```
d = a * b       (multiply gate)
e = d + c       (add gate)
L = e^2         (power gate)
```

Backward pass (applying chain rule from output to inputs):
```
dL/dL = 1                           (seed gradient)
dL/de = 2 * e                       (derivative of e^2)
dL/dd = dL/de * de/dd = dL/de * 1   (add gate passes gradient through)
dL/dc = dL/de * de/dc = dL/de * 1   (add gate passes gradient through)
dL/da = dL/dd * dd/da = dL/dd * b   (multiply gate: gradient w.r.t. a is b)
dL/db = dL/dd * dd/db = dL/dd * a   (multiply gate: gradient w.r.t. b is a)
```

### 4.4 Gradient Patterns in Common Operations

Understanding these patterns makes implementing backprop intuitive:

| Operation | Forward | Local gradient (dout/din) |
|-----------|---------|--------------------------|
| Addition: `c = a + b` | Sum of inputs | `dc/da = 1`, `dc/db = 1` (distributes gradient) |
| Multiplication: `c = a * b` | Product of inputs | `dc/da = b`, `dc/db = a` (swaps and scales) |
| Power: `c = a^n` | Raise to power | `dc/da = n * a^(n-1)` (power rule) |
| ReLU: `c = max(0, a)` | Thresholding | `dc/da = 1 if a > 0, else 0` (routes or blocks) |
| Max: `c = max(a, b)` | Maximum | Gradient flows to the larger input only |
| Exp: `c = e^a` | Exponentiation | `dc/da = e^a = c` (self-derivative) |

### 4.5 Why Reverse Mode?

There are two modes of automatic differentiation:
- **Forward mode**: Computes `d(output)/d(one input)` in one pass. Efficient when there are few inputs and many outputs.
- **Reverse mode**: Computes `d(one output)/d(all inputs)` in one pass. Efficient when there is one output (the loss) and many inputs (the parameters).

Neural network training has exactly the structure reverse mode is designed for: one scalar loss and millions/billions of parameters. This is why backpropagation (reverse-mode autodiff) is the standard.

---

## 5. Learning Path

### Phase 1: Build Intuition (1-2 days)

1. **Watch 3Blue1Brown's series** (Chapters 1-4, ~1.5 hours total)
   - Start with ["But what is a neural network?"](https://www.youtube.com/watch?v=aircAruvnKk) for visual intuition
   - Then ["Gradient descent, how neural networks learn"](https://www.youtube.com/watch?v=IHZwWFHWa-w)
   - Then ["What is backpropagation really doing?"](https://www.youtube.com/watch?v=Ilg3gGewQ5U) for conceptual understanding
   - Finish with ["Backpropagation calculus"](https://www.youtube.com/watch?v=tIeHLnjs5U8) for the math

2. **Read CS231n backprop notes**: [https://cs231n.github.io/optimization-2/](https://cs231n.github.io/optimization-2/)
   - Focus on the "intuitive understanding of backpropagation" section
   - Pay attention to the gate-level patterns (add distributes, mul swaps, max routes)

### Phase 2: Build from Scratch (2-3 days)

3. **Watch Karpathy's micrograd lecture** (~2.5 hours): [https://www.youtube.com/watch?v=VMj-3S1tku0](https://www.youtube.com/watch?v=VMj-3S1tku0)
   - Code along -- build your own `Value` class as you watch
   - Pause at each step and predict what comes next
   - Draw out the computational graphs on paper

4. **Study the micrograd source code**:
   - Read `engine.py`: [https://github.com/karpathy/micrograd/blob/master/micrograd/engine.py](https://github.com/karpathy/micrograd/blob/master/micrograd/engine.py)
   - Read `nn.py`: [https://github.com/karpathy/micrograd/blob/master/micrograd/nn.py](https://github.com/karpathy/micrograd/blob/master/micrograd/nn.py)
   - Run the demo notebook: [https://github.com/karpathy/micrograd/blob/master/demo.ipynb](https://github.com/karpathy/micrograd/blob/master/demo.ipynb)

5. **Complete the exercises** from the video description (available in the nn-zero-to-hero repo)

### Phase 3: Deepen Understanding (2-3 days)

6. **Read the original paper**: Rumelhart, Hinton, Williams (1986)
   - PDF: [https://gwern.net/doc/ai/nn/1986-rumelhart-2.pdf](https://gwern.net/doc/ai/nn/1986-rumelhart-2.pdf)
   - Focus on understanding why hidden layers + backprop was a breakthrough
   - The paper is short (4 pages) and remarkably readable

7. **Read Deep Learning book, Chapter 6** (sections 6.1-6.5):
   - [https://www.deeplearningbook.org/contents/mlp.html](https://www.deeplearningbook.org/contents/mlp.html)
   - Section 6.5 covers back-propagation and computational graphs formally
   - This provides the rigorous mathematical framework

8. **Connect to PyTorch**:
   - Work through ["Automatic Differentiation with torch.autograd"](https://docs.pytorch.org/tutorials/beginner/basics/autogradqs_tutorial.html)
   - Verify micrograd results against PyTorch (as Karpathy does in the video)
   - Understand what PyTorch adds beyond micrograd (tensors, GPU, optimizers)

### Phase 4: Extend and Experiment (optional, 1-2 days)

9. **Extend micrograd** with additional operations:
   - Add `tanh`, `sigmoid`, `exp`, `log` operations
   - Add support for matrix operations (move from scalar to vector)
   - Implement additional loss functions (MSE, cross-entropy)

10. **Explore community implementations** for different perspectives:
    - TypeScript: [https://github.com/trekhleb/micrograd-ts](https://github.com/trekhleb/micrograd-ts)
    - Rust: [https://github.com/danielway/micrograd-rs](https://github.com/danielway/micrograd-rs)

---

## 6. Key Takeaways for the LLM101n Journey

- **Backpropagation is not magic**. It is a direct, mechanical application of the chain rule over a computational graph. Micrograd makes this completely transparent.
- **The same algorithm scales**. The backprop that trains a 2-layer MLP in micrograd is conceptually identical to what trains GPT-4. The difference is engineering (tensors, GPUs, distributed computing), not mathematics.
- **Gradients are the foundation**. Every subsequent chapter -- attention, transformers, optimization, finetuning -- builds on the gradient computation introduced here.
- **Autograd enables experimentation**. Once you have an autograd engine, you can try any differentiable architecture and the gradients come for free. This is why frameworks like PyTorch are so powerful.
- **Understanding the backward pass is essential** for debugging, understanding training dynamics, and reasoning about why certain architectures work or fail.

---

## References (Consolidated)

1. Karpathy, A. "The spelled-out intro to neural networks and backpropagation: building micrograd." YouTube, 2022. [https://www.youtube.com/watch?v=VMj-3S1tku0](https://www.youtube.com/watch?v=VMj-3S1tku0)
2. Karpathy, A. micrograd GitHub repository. [https://github.com/karpathy/micrograd](https://github.com/karpathy/micrograd)
3. Karpathy, A. nn-zero-to-hero GitHub repository. [https://github.com/karpathy/nn-zero-to-hero](https://github.com/karpathy/nn-zero-to-hero)
4. Karpathy, A. "Neural Networks: Zero to Hero" course page. [https://karpathy.ai/zero-to-hero.html](https://karpathy.ai/zero-to-hero.html)
5. Rumelhart, D.E., Hinton, G.E., Williams, R.J. "Learning representations by back-propagating errors." Nature 323, 533-536 (1986). [https://www.nature.com/articles/323533a0](https://www.nature.com/articles/323533a0)
6. Sanderson, G. (3Blue1Brown). Neural Networks series. [https://www.3blue1brown.com/topics/neural-networks](https://www.3blue1brown.com/topics/neural-networks)
7. Goodfellow, I., Bengio, Y., Courville, A. Deep Learning. MIT Press, 2016. [https://www.deeplearningbook.org/](https://www.deeplearningbook.org/)
8. CS231n: Convolutional Neural Networks for Visual Recognition -- Backpropagation notes. [https://cs231n.github.io/optimization-2/](https://cs231n.github.io/optimization-2/)
9. PyTorch autograd documentation. [https://docs.pytorch.org/docs/stable/autograd.html](https://docs.pytorch.org/docs/stable/autograd.html)
