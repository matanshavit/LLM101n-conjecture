# Chapter 17: Multimodal (VQVAE, Diffusion Transformer)

> The final chapter of LLM101n: our Storyteller AI learns to "illustrate" its stories by generating images from text. This connects the language modeling journey (Chapters 1-16) to the visual domain, treating images as another form of token sequence.

---

## Table of Contents

1. [VQ-VAE Concepts: From Pixels to Discrete Tokens](#1-vq-vae-concepts-from-pixels-to-discrete-tokens)
2. [Diffusion Concepts: Learning to Denoise](#2-diffusion-concepts-learning-to-denoise)
3. [Modern Architectures](#3-modern-architectures)
4. [Key Resources](#4-key-resources)
5. [Implementation Guide](#5-implementation-guide)
6. [Storyteller Connection: Tying It All Together](#6-storyteller-connection-tying-it-all-together)

---

## 1. VQ-VAE Concepts: From Pixels to Discrete Tokens

The central insight of this section is that images can be converted into sequences of discrete tokens, just like text. This makes it possible to apply the same transformer-based language modeling techniques from earlier chapters to the visual domain.

### 1.1 Autoencoders

An **autoencoder** is a neural network trained to reconstruct its input through a bottleneck. It consists of two parts:

- **Encoder**: Compresses the input (e.g., a 256x256 image) into a lower-dimensional **latent representation** (e.g., a 32x32 feature map).
- **Decoder**: Reconstructs the original input from the latent representation.

The bottleneck forces the network to learn a compressed, meaningful representation of the data. The training objective is simply to minimize reconstruction error (e.g., MSE between input and output pixels).

**Key limitation**: The latent space of a vanilla autoencoder is unstructured. You cannot meaningfully sample from it or interpolate between points, which makes it unsuitable for generation.

### 1.2 Variational Autoencoders (VAEs)

**Variational Autoencoders** (Kingma & Welling, 2013) address this limitation by making the latent space probabilistic:

- The encoder outputs **parameters of a distribution** (mean and variance) rather than a fixed vector.
- During training, a latent vector is **sampled** from this distribution (using the reparameterization trick to allow backpropagation).
- A **KL divergence** term in the loss function regularizes the latent space to be close to a standard Gaussian, ensuring smooth interpolation and meaningful sampling.

**Loss = Reconstruction Loss + KL Divergence**

VAEs produce blurry images because the reconstruction loss (typically MSE) averages over possible outputs. But they introduced the critical idea of a **structured, sampleable latent space**.

### 1.3 VQ-VAE: Vector Quantized Variational Autoencoder

**VQ-VAE** (van den Oord et al., 2017) replaces the continuous latent space with a **discrete codebook**, fundamentally changing the game:

**Architecture:**
1. **Encoder** maps input image to a grid of continuous latent vectors (e.g., 32x32 vectors).
2. **Vector Quantization** replaces each continuous vector with its **nearest neighbor** from a learned **codebook** of K embedding vectors (e.g., K=8192). Each spatial position becomes a discrete index into the codebook.
3. **Decoder** reconstructs the image from the quantized vectors.

**Training involves three losses:**
- **Reconstruction loss**: How well the decoder reconstructs from quantized codes.
- **Codebook loss**: Moves codebook vectors toward encoder outputs (since nearest-neighbor is non-differentiable, the gradient is passed through via a "straight-through estimator").
- **Commitment loss**: Encourages encoder outputs to stay close to codebook entries.

**Why discrete codes matter:**
- An image becomes a sequence of discrete tokens (codebook indices), exactly like a sentence is a sequence of word tokens.
- You can train an **autoregressive model** (transformer) over these image tokens, just as GPT models text tokens.
- The prior over image tokens is **learned** (not fixed as in VAEs), typically with a PixelCNN or transformer.

**VQ-VAE-2** (Razavi et al., 2019) extended this with a hierarchical structure using multiple codebooks at different resolutions, generating high-fidelity 256x256 images.

### 1.4 VQ-GAN: Adding Adversarial Training

**VQ-GAN** (Esser et al., 2021, "Taming Transformers for High-Resolution Image Synthesis") significantly improved image quality by combining VQ-VAE with adversarial training:

**Key innovations over VQ-VAE:**
- **Perceptual loss** replaces pixel-level MSE, comparing features from a pretrained network (e.g., VGG) rather than raw pixels.
- **Patch-based discriminator** (adversarial/GAN loss) ensures the decoded images look realistic at a local patch level, dramatically reducing blurriness.
- **Transformer prior** replaces PixelCNN: after learning the codebook, an autoregressive transformer models the sequence of image tokens, enabling high-resolution generation.

**The VQ-GAN pipeline:**
1. Train the VQ-GAN (encoder + codebook + decoder + discriminator) to compress images into discrete token grids.
2. Train a GPT-like transformer to model the sequence of codebook indices.
3. At generation time: sample tokens autoregressively from the transformer, then decode them through the VQ-GAN decoder to produce an image.

This is the architecture that makes the **"images as text" analogy** concrete: a transformer generates a sequence of image tokens, just as GPT generates a sequence of text tokens.

### 1.5 Image Tokenization: The Bridge Between Vision and Language

The progression from autoencoders to VQ-GAN establishes a critical pipeline for multimodal AI:

```
Image (256x256x3 pixels)
  --> Encoder --> Continuous latents (32x32 vectors)
  --> Vector Quantization --> Discrete tokens (32x32 codebook indices = 1024 tokens)
  --> These tokens can be modeled by a transformer, just like text tokens
  --> Decoder --> Reconstructed image
```

**Modern image tokenizers** used in production systems (e.g., the autoencoder in Stable Diffusion) typically:
- Compress images by a factor of 8x (256x256 -> 32x32 latent grid).
- Use a codebook of 8192-16384 entries.
- Achieve high reconstruction quality through adversarial and perceptual losses.
- Are trained separately from the generation model and kept frozen during generation training.

This idea was central to the original **DALL-E** (Ramesh et al., 2021), which used a discrete VAE (dVAE) to tokenize images and then trained a 12-billion parameter autoregressive transformer to jointly model text and image tokens as a single stream.

---

## 2. Diffusion Concepts: Learning to Denoise

While VQ-VAE/VQ-GAN approaches treat image generation as a token prediction problem, **diffusion models** take a fundamentally different approach: they learn to gradually remove noise from a noisy image.

### 2.1 The Forward Process (Noising)

The forward diffusion process gradually adds Gaussian noise to a data sample over T timesteps:

```
x_0 (clean image) -> x_1 -> x_2 -> ... -> x_T (pure noise)
```

At each step t, a small amount of noise is added according to a **variance schedule** {beta_1, ..., beta_T}:

```
q(x_t | x_{t-1}) = N(x_t; sqrt(1 - beta_t) * x_{t-1}, beta_t * I)
```

A key mathematical property allows jumping directly to any timestep without iterating:

```
q(x_t | x_0) = N(x_t; sqrt(alpha_bar_t) * x_0, (1 - alpha_bar_t) * I)
```

where `alpha_bar_t = product(1 - beta_i)` for i=1 to t. This means during training, we can efficiently sample any noisy version of an image in one step.

For large enough T (typically T=1000) and appropriate beta schedule, x_T is approximately pure isotropic Gaussian noise.

### 2.2 The Reverse Process (Denoising)

If we could reverse each noising step, we could start from pure noise and generate a clean image. The reverse process is also Gaussian (for small enough beta):

```
p_theta(x_{t-1} | x_t) = N(x_{t-1}; mu_theta(x_t, t), sigma_t^2 * I)
```

A neural network (parameterized by theta) learns to predict the mean `mu_theta` of this reverse distribution. In practice, the network typically predicts the **noise** that was added (epsilon), and the mean is derived from this prediction.

### 2.3 DDPM: Denoising Diffusion Probabilistic Models

**DDPM** (Ho et al., 2020) made diffusion models practical for high-quality image generation:

**Training (simplified):**
1. Sample a clean image x_0 from the dataset.
2. Sample a random timestep t uniformly from {1, ..., T}.
3. Sample random noise epsilon from N(0, I).
4. Create noisy image: x_t = sqrt(alpha_bar_t) * x_0 + sqrt(1 - alpha_bar_t) * epsilon.
5. Train the network to predict the noise: minimize ||epsilon - epsilon_theta(x_t, t)||^2.

**Sampling (generation):**
1. Start with x_T sampled from N(0, I).
2. For t = T, T-1, ..., 1: predict noise epsilon_theta(x_t, t), compute x_{t-1}.
3. Return x_0.

**Architecture**: DDPM used a **U-Net** with:
- Residual blocks at each resolution.
- Self-attention layers at lower resolutions (16x16, 8x8).
- Timestep embeddings (sinusoidal, like positional encodings in transformers) injected into each residual block.
- Skip connections between encoder and decoder paths.

**DDIM** (Song et al., 2020) later showed that the reverse process can be made **deterministic** and accelerated to far fewer steps (10-50 instead of 1000), using a non-Markovian formulation.

### 2.4 Latent Diffusion Models (Stable Diffusion)

**Latent Diffusion Models** (Rombach et al., 2022) introduced a crucial efficiency improvement: run the diffusion process in the **latent space** of a pretrained autoencoder rather than in pixel space.

**Architecture:**
1. **Pretrained Autoencoder** (VAE/VQ-GAN): Compresses images from pixel space (e.g., 512x512x3) to a much smaller latent space (e.g., 64x64x4). This autoencoder is trained separately and frozen.
2. **Diffusion Model (U-Net)**: Operates in the compressed latent space. Much cheaper computationally than pixel-space diffusion.
3. **Conditioning Mechanism**: Text prompts are encoded by a text encoder (e.g., CLIP) and injected into the U-Net via **cross-attention** layers.

**Why latent space?**
- A 512x512x3 image has 786,432 dimensions. The latent space might be 64x64x4 = 16,384 dimensions (48x compression).
- The perceptually important structure is preserved; only imperceptible high-frequency detail is removed by the autoencoder.
- Training and inference are dramatically faster and cheaper.

This is the architecture behind **Stable Diffusion** (v1.x and v2.x), which democratized high-quality text-to-image generation.

### 2.5 Text Conditioning: CLIP and T5

For text-to-image generation, the diffusion model needs to understand text prompts. Two key text encoders are used:

**CLIP** (Radford et al., 2021):
- Trained on 400M image-text pairs with a contrastive objective: learn to match images with their captions.
- The text encoder from CLIP provides embeddings that are well-aligned with visual concepts.
- Used in Stable Diffusion v1.x/v2.x and many other models.
- Limitation: CLIP has a 77-token context window and was trained primarily on short captions.

**T5** (Raffel et al., 2020):
- A large text-to-text transformer encoder-decoder, pretrained on massive text corpora.
- Provides richer, more detailed text understanding than CLIP.
- Used in Imagen (Google), Stable Diffusion 3, and FLUX alongside CLIP.
- Longer context window and better understanding of complex prompts.

Modern systems (SD3, FLUX) use **multiple text encoders** simultaneously (e.g., two CLIP models + T5) and concatenate or combine their embeddings for richer text conditioning.

### 2.6 Classifier-Free Guidance (CFG)

**Classifier-Free Guidance** (Ho & Salimans, 2022) is a critical technique for improving text-image alignment at inference time:

**Training:**
- During training, the conditioning signal (text) is randomly dropped (replaced with null/empty embedding) some percentage of the time (e.g., 10%).
- This trains the model to work both conditionally (with text) and unconditionally (without text).

**Inference:**
- At each denoising step, run the model twice: once with the text prompt (conditional), once without (unconditional).
- Extrapolate away from the unconditional prediction toward the conditional prediction:

```
epsilon_guided = epsilon_unconditional + guidance_scale * (epsilon_conditional - epsilon_unconditional)
```

- A higher **guidance scale** (e.g., 7.5) produces images that more closely match the text prompt but with less diversity. Lower values produce more diverse but less prompt-adherent images.

CFG is used in essentially all modern text-to-image systems and is one of the most impactful techniques in the field.

### 2.7 Diffusion Transformers (DiT)

**Diffusion Transformers** (Peebles & Xie, 2023) replace the U-Net backbone with a **transformer**, connecting diffusion models to the scaling laws and architectural advances of LLMs:

**Architecture:**
1. **Patchify**: The noisy latent image (e.g., 32x32x4) is divided into non-overlapping patches (e.g., 2x2), each flattened and linearly projected to create a sequence of patch tokens.
2. **Transformer blocks**: Standard transformer blocks (self-attention + FFN) process the sequence, with conditioning (timestep, class label) injected via **adaptive layer norm (adaLN-Zero)**.
3. **Unpatchify**: The output sequence is reshaped back to the latent spatial dimensions.

**Why transformers over U-Nets?**
- **Scalability**: Transformers follow clear scaling laws. DiT showed that increasing model size (depth, width) and reducing patch size consistently improves generation quality (lower FID scores).
- **Architectural simplicity**: No need for skip connections, multi-resolution branches, or specialized downsampling/upsampling layers.
- **Unification**: The same transformer architecture used for text (GPT) now handles images, enabling true multimodal models.

DiT-XL/2 achieved a state-of-the-art FID of 2.27 on class-conditional ImageNet 256x256, outperforming all prior diffusion models.

DiT is the foundation for Stable Diffusion 3, FLUX, and Sora (OpenAI's video generation model).

---

## 3. Modern Architectures

### 3.1 Stable Diffusion 3

**Paper**: "Scaling Rectified Flow Transformers for High-Resolution Image Synthesis" (Esser et al., 2024)

Stable Diffusion 3 represents a major architectural shift from previous Stable Diffusion versions:

**Key innovations:**

1. **MMDiT (Multimodal Diffusion Transformer)**: Instead of a standard DiT that only processes image tokens, MMDiT uses **separate sets of weights** for image and text tokens, while allowing them to interact through joint attention layers. This means text and image information flow bidirectionally, improving text comprehension and typography.

2. **Rectified Flow (RF)**: Replaces the traditional DDPM noise schedule with a formulation that connects data and noise on a **linear trajectory**. This produces straighter inference paths, allowing high-quality generation with fewer sampling steps.

3. **Triple text encoding**: Uses two CLIP models (OpenCLIP-ViT/G and CLIP-ViT/L) plus a T5-XXL encoder. The CLIP embeddings are used for pooled conditioning, while T5 provides detailed sequence-level conditioning.

4. **Improved VAE**: A 16-channel VAE (up from 4 channels in SD 1.x/2.x) provides better reconstruction quality.

**Model variants**: Released in sizes from 800M to 8B parameters.

- Paper: [https://arxiv.org/abs/2403.03206](https://arxiv.org/abs/2403.03206)
- Model: [https://huggingface.co/stabilityai/stable-diffusion-3-medium](https://huggingface.co/stabilityai/stable-diffusion-3-medium)

### 3.2 FLUX

**Developed by**: Black Forest Labs (founded by the original Stable Diffusion creators: Robin Rombach, Andreas Blattmann, Patrick Esser)

FLUX builds on the same foundational ideas as SD3 (rectified flow + transformers) but with architectural refinements:

**Key features:**

1. **Hybrid architecture**: Combines multimodal transformer blocks (where text and image tokens attend to each other) with parallel transformer blocks (where they are processed independently), totaling 12 billion parameters.

2. **Rotary Positional Embeddings (RoPE)**: Borrowed from modern LLMs (used in LLaMA), replacing absolute or sinusoidal position encodings for better handling of varying resolutions.

3. **Parallel attention layers**: Processes attention and feed-forward computations in parallel rather than sequentially, improving hardware efficiency.

4. **Flow matching**: Like SD3, uses a flow matching objective (generalization of diffusion) for training.

**Model variants:**
- **FLUX.1 [pro]**: Best quality, proprietary, available via API.
- **FLUX.1 [dev]**: Open-weight, guidance-distilled for efficient inference. 12B parameters.
- **FLUX.1 [schnell]**: Fastest, uses latent adversarial diffusion distillation for 1-4 step generation. Apache 2.0 license.

- Official site: [https://bfl.ai/](https://bfl.ai/)
- FLUX.1-dev model: [https://huggingface.co/black-forest-labs/FLUX.1-dev](https://huggingface.co/black-forest-labs/FLUX.1-dev)
- FLUX.1-schnell model: [https://huggingface.co/black-forest-labs/FLUX.1-schnell](https://huggingface.co/black-forest-labs/FLUX.1-schnell)
- GitHub: [https://github.com/black-forest-labs/flux](https://github.com/black-forest-labs/flux)

### 3.3 DALL-E 3

**Developed by**: OpenAI (Betker et al., 2023)

DALL-E 3 took a different approach to improving image generation, focusing on the **data** rather than the architecture:

**Key insight**: The quality of text-image models is bottlenecked by the quality of their training captions, not just model architecture.

**Approach:**
1. Trained a specialized **image captioner** to generate highly detailed, descriptive captions for training images (replacing noisy alt-text from the web).
2. Trained the diffusion model on these high-quality synthetic captions.
3. Result: dramatically improved prompt following and text rendering.

**Technical details:**
- Uses a diffusion model architecture (specific details not fully disclosed in the paper).
- Integrated natively into ChatGPT, allowing conversational prompt refinement.
- Demonstrates that **data quality** is as important as model architecture.

**Historical context of the DALL-E family:**
- **DALL-E 1** (Ramesh et al., 2021): Used a dVAE to tokenize images + a 12B parameter autoregressive transformer. Demonstrated zero-shot text-to-image generation. Paper: [https://arxiv.org/abs/2102.12092](https://arxiv.org/abs/2102.12092)
- **DALL-E 2** (Ramesh et al., 2022): Switched to a diffusion-based approach using CLIP embeddings. Paper: [https://arxiv.org/abs/2204.06125](https://arxiv.org/abs/2204.06125)
- **DALL-E 3** (Betker et al., 2023): Focused on caption quality improvement. Paper: [https://cdn.openai.com/papers/dall-e-3.pdf](https://cdn.openai.com/papers/dall-e-3.pdf)

---

## 4. Key Resources

### 4.1 Foundational Papers

| Paper | Authors | Year | Link |
|-------|---------|------|------|
| Neural Discrete Representation Learning (VQ-VAE) | van den Oord, Vinyals, Kavukcuoglu | 2017 | [arxiv.org/abs/1711.00937](https://arxiv.org/abs/1711.00937) |
| Taming Transformers for High-Resolution Image Synthesis (VQ-GAN) | Esser, Rombach, Ommer | 2021 | [arxiv.org/abs/2012.09841](https://arxiv.org/abs/2012.09841) |
| Denoising Diffusion Probabilistic Models (DDPM) | Ho, Jain, Abbeel | 2020 | [arxiv.org/abs/2006.11239](https://arxiv.org/abs/2006.11239) |
| Denoising Diffusion Implicit Models (DDIM) | Song, Meng, Ermon | 2020 | [arxiv.org/abs/2010.02502](https://arxiv.org/abs/2010.02502) |
| Classifier-Free Diffusion Guidance | Ho, Salimans | 2022 | [arxiv.org/abs/2207.12598](https://arxiv.org/abs/2207.12598) |
| High-Resolution Image Synthesis with Latent Diffusion Models | Rombach, Blattmann, Lorenz, Esser, Ommer | 2022 | [arxiv.org/abs/2112.10752](https://arxiv.org/abs/2112.10752) |
| Scalable Diffusion Models with Transformers (DiT) | Peebles, Xie | 2023 | [arxiv.org/abs/2212.09748](https://arxiv.org/abs/2212.09748) |
| Learning Transferable Visual Models (CLIP) | Radford et al. | 2021 | [arxiv.org/abs/2103.00020](https://arxiv.org/abs/2103.00020) |
| Scaling Rectified Flow Transformers (SD3) | Esser et al. | 2024 | [arxiv.org/abs/2403.03206](https://arxiv.org/abs/2403.03206) |
| Zero-Shot Text-to-Image Generation (DALL-E) | Ramesh et al. | 2021 | [arxiv.org/abs/2102.12092](https://arxiv.org/abs/2102.12092) |
| Improving Image Generation with Better Captions (DALL-E 3) | Betker et al. | 2023 | [cdn.openai.com/papers/dall-e-3.pdf](https://cdn.openai.com/papers/dall-e-3.pdf) |

### 4.2 Blog Posts and Tutorials

- **Lilian Weng - "What are Diffusion Models?"**: Comprehensive mathematical walkthrough of diffusion models, continuously updated with new developments (classifier-free guidance, latent diffusion, consistency models). One of the best single resources on the topic.
  [https://lilianweng.github.io/posts/2021-07-11-diffusion-models/](https://lilianweng.github.io/posts/2021-07-11-diffusion-models/)

- **Lilian Weng - "Diffusion Models for Video Generation"**: Companion post covering extensions to video.
  [https://lilianweng.github.io/posts/2024-04-12-diffusion-video/](https://lilianweng.github.io/posts/2024-04-12-diffusion-video/)

- **HuggingFace - "The Annotated Diffusion Model"**: Step-by-step PyTorch implementation of DDPM with mathematical explanation. Based on Phil Wang's implementation. Excellent for building from scratch.
  [https://huggingface.co/blog/annotated-diffusion](https://huggingface.co/blog/annotated-diffusion)

- **HuggingFace Diffusion Course**: Free, structured course covering diffusion theory and the Diffusers library across 4 units.
  [https://huggingface.co/learn/diffusion-course/en/unit0/1](https://huggingface.co/learn/diffusion-course/en/unit0/1)

- **The Illustrated VQGAN**: Visual walkthrough of VQ-GAN architecture.
  [https://ljvmiranda921.github.io/notebook/2021/08/08/clip-vqgan/](https://ljvmiranda921.github.io/notebook/2021/08/08/clip-vqgan/)

- **Jaan Altosaar - "Tutorial: What is a Variational Autoencoder?"**: Clear introduction to VAE fundamentals.
  [https://jaan.io/what-is-variational-autoencoder-vae-tutorial/](https://jaan.io/what-is-variational-autoencoder-vae-tutorial/)

- **Tutorial on Variational Autoencoders** (Doersch, 2016): Academic tutorial paper on VAEs.
  [https://arxiv.org/abs/1606.05908](https://arxiv.org/abs/1606.05908)

### 4.3 Code Repositories

- **HuggingFace Diffusers**: The standard library for diffusion models in PyTorch. Supports Stable Diffusion, FLUX, DiT, and many more. Includes pipelines for inference, training scripts, and schedulers.
  [https://github.com/huggingface/diffusers](https://github.com/huggingface/diffusers)
  Docs: [https://huggingface.co/docs/diffusers/en/index](https://huggingface.co/docs/diffusers/en/index)

- **CompVis/latent-diffusion**: Original Latent Diffusion Models implementation (precursor to Stable Diffusion).
  [https://github.com/CompVis/latent-diffusion](https://github.com/CompVis/latent-diffusion)

- **CompVis/taming-transformers**: Original VQ-GAN implementation.
  [https://github.com/CompVis/taming-transformers](https://github.com/CompVis/taming-transformers)

- **facebookresearch/DiT**: Official DiT implementation (PyTorch).
  [https://github.com/facebookresearch/DiT](https://github.com/facebookresearch/DiT)

- **hojonathanho/diffusion**: Original DDPM implementation (TensorFlow).
  [https://github.com/hojonathanho/diffusion](https://github.com/hojonathanho/diffusion)

- **black-forest-labs/flux**: Official FLUX inference code.
  [https://github.com/black-forest-labs/flux](https://github.com/black-forest-labs/flux)

- **lucidrains/mmdit**: Clean PyTorch implementation of a single MMDiT layer (from SD3).
  [https://github.com/lucidrains/mmdit](https://github.com/lucidrains/mmdit)

- **zalandoresearch/pytorch-vq-vae**: Clean PyTorch VQ-VAE implementation.
  [https://github.com/zalandoresearch/pytorch-vq-vae](https://github.com/zalandoresearch/pytorch-vq-vae)

- **MishaLaskin/vqvae**: Simple PyTorch VQ-VAE with clear code structure.
  [https://github.com/MishaLaskin/vqvae](https://github.com/MishaLaskin/vqvae)

- **dome272/VQGAN-pytorch**: Community PyTorch VQ-GAN implementation.
  [https://github.com/dome272/VQGAN-pytorch](https://github.com/dome272/VQGAN-pytorch)

### 4.4 Video Lectures

- **Andrej Karpathy**: While there is no dedicated LLM101n video for this chapter, Karpathy's approach throughout the course has been building everything from scratch. The natural extension of his transformer work to image tokens follows directly from the VQ-VAE/DiT pipeline.

- **Yannic Kilcher** covers many of the papers listed above in detailed video explanations on YouTube.

- **The AI Epiphany** (Aleksa Gordic) has video walkthroughs of DDPM, Latent Diffusion, and DiT papers.

---

## 5. Implementation Guide

### 5.1 Recommended Learning Path

The implementation journey mirrors the conceptual progression:

**Step 1: Build a VQ-VAE from scratch**
- Start with a simple autoencoder on MNIST or CIFAR-10.
- Add vector quantization with a codebook.
- Implement the straight-through estimator for gradient flow.
- Verify reconstruction quality and codebook utilization.
- Reference: [zalandoresearch/pytorch-vq-vae](https://github.com/zalandoresearch/pytorch-vq-vae)

**Step 2: Build a basic DDPM**
- Implement the forward noising process and variance schedule.
- Build a simple U-Net with timestep conditioning.
- Train the noise prediction objective on MNIST/CIFAR-10.
- Implement the reverse sampling loop.
- Reference: [HuggingFace Annotated Diffusion Model](https://huggingface.co/blog/annotated-diffusion)

**Step 3: Add text conditioning**
- Encode text prompts with a pretrained CLIP text encoder.
- Add cross-attention layers to inject text embeddings into the U-Net.
- Implement classifier-free guidance at inference time.
- Reference: [HuggingFace Diffusers training tutorial](https://huggingface.co/docs/diffusers/tutorials/basic_training)

**Step 4: Move to latent diffusion**
- Use a pretrained VAE to encode images to latent space.
- Train the diffusion model in latent space.
- This is where the HuggingFace Diffusers library becomes essential.

**Step 5: Replace U-Net with a transformer (DiT)**
- Implement patchification of latent representations.
- Build transformer blocks with adaLN-Zero conditioning.
- Reference: [facebookresearch/DiT](https://github.com/facebookresearch/DiT)

### 5.2 Using HuggingFace Diffusers

The Diffusers library provides high-level pipelines and low-level components:

**Quick start - text-to-image generation:**
```python
from diffusers import DiffusionPipeline
import torch

# Load a pretrained model (e.g., Stable Diffusion 3)
pipe = DiffusionPipeline.from_pretrained(
    "stabilityai/stable-diffusion-3-medium-diffusers",
    torch_dtype=torch.float16
)
pipe = pipe.to("cuda")

# Generate an image
image = pipe(
    "A knight riding a dragon over a medieval castle at sunset",
    num_inference_steps=28,
    guidance_scale=7.0
).images[0]

image.save("illustration.png")
```

**Key Diffusers concepts:**
- **Pipelines**: End-to-end inference (text encoder + scheduler + model + VAE decoder).
- **Schedulers**: Control the noise schedule and sampling strategy (DDPM, DDIM, Euler, DPM-Solver, etc.).
- **Models**: The neural networks (UNet2DConditionModel, Transformer2DModel, AutoencoderKL).
- **Training utilities**: LoRA fine-tuning, DreamBooth, textual inversion.

**Using FLUX:**
```python
from diffusers import FluxPipeline
import torch

pipe = FluxPipeline.from_pretrained(
    "black-forest-labs/FLUX.1-schnell",
    torch_dtype=torch.bfloat16
)
pipe = pipe.to("cuda")

image = pipe(
    "An illustrated scene from a fairy tale, watercolor style",
    num_inference_steps=4,  # FLUX.1-schnell is optimized for few steps
    guidance_scale=0.0      # schnell does not use CFG
).images[0]
```

### 5.3 Building a VQ-VAE from Scratch (Minimal Example)

Core components to implement:

```python
import torch
import torch.nn as nn
import torch.nn.functional as F

class VectorQuantizer(nn.Module):
    """The heart of VQ-VAE: maps continuous vectors to discrete codebook entries."""
    def __init__(self, num_embeddings, embedding_dim, commitment_cost=0.25):
        super().__init__()
        self.embedding = nn.Embedding(num_embeddings, embedding_dim)
        self.embedding.weight.data.uniform_(-1/num_embeddings, 1/num_embeddings)
        self.commitment_cost = commitment_cost

    def forward(self, z_e):
        # z_e: (B, C, H, W) - encoder output
        # Reshape for distance computation
        z_e_perm = z_e.permute(0, 2, 3, 1).contiguous()  # (B, H, W, C)
        flat = z_e_perm.view(-1, z_e_perm.shape[-1])      # (B*H*W, C)

        # Find nearest codebook entry for each vector
        distances = torch.cdist(flat, self.embedding.weight)
        indices = distances.argmin(dim=1)  # (B*H*W,)

        # Quantize: replace each vector with its nearest codebook entry
        z_q = self.embedding(indices).view(z_e_perm.shape)

        # Losses
        codebook_loss = F.mse_loss(z_q.detach(), z_e_perm)  # Move codebook toward encoder
        commitment_loss = F.mse_loss(z_q, z_e_perm.detach())  # Keep encoder committed

        # Straight-through estimator: copy gradients from z_q to z_e
        z_q_st = z_e_perm + (z_q - z_e_perm).detach()

        vq_loss = codebook_loss + self.commitment_cost * commitment_loss
        return z_q_st.permute(0, 3, 1, 2), vq_loss, indices
```

This minimal vector quantizer captures the core idea. A full implementation would add an encoder (convolutional), decoder (transposed convolutional), and training loop with reconstruction loss + VQ loss.

---

## 6. Storyteller Connection: Tying It All Together

### 6.1 The Full Picture

The LLM101n course builds a Storyteller AI that can write stories (Chapters 1-16) and illustrate them (Chapter 17). Here is how the entire pipeline connects:

```
User prompt: "Tell me a story about a brave knight"
          |
          v
   [Text Generation - Chapters 1-16]
   Transformer LLM generates story text:
   "Once upon a time, a brave knight named Sir Aldric
    rode through the enchanted forest..."
          |
          v
   [Scene Extraction]
   Identify key moments to illustrate:
   "A knight in silver armor riding through a dark,
    magical forest with glowing mushrooms"
          |
          v
   [Image Generation - Chapter 17]
   Text-to-image model (e.g., Diffusion Transformer)
   generates an illustration for each scene
          |
          v
   [Deployment - Chapter 16]
   Web app presents illustrated story to user
```

### 6.2 Architecture Options

There are three main approaches to building a system that generates both text and images:

**Option A: Separate Models (Most Practical)**
- Use a text LLM (built in Chapters 1-16) for story generation.
- Use a separate diffusion model (e.g., Stable Diffusion 3 or FLUX via Diffusers) for illustration.
- The text LLM generates both the story and descriptive prompts for the image model.
- **Pros**: Each model is optimized for its task. Easiest to build and deploy.
- **Cons**: No shared understanding between text and image models. Requires prompt engineering to bridge them.

**Option B: Unified Token Space (DALL-E 1 / Chameleon Approach)**
- Tokenize both text (BPE from Chapter 6) and images (VQ-VAE from this chapter) into a shared discrete vocabulary.
- Train a single autoregressive transformer to model interleaved text and image token sequences.
- This is the approach of DALL-E 1 (Ramesh et al., 2021) and Meta's Chameleon (2024), which treats both modalities as token sequences in one unified model.
- **Pros**: True multimodal understanding. Single model handles everything.
- **Cons**: Very expensive to train. Image quality may lag behind specialized diffusion models.

**Option C: LLM + Diffusion Hybrid**
- Use an LLM as the "brain" that generates text and produces conditioning signals.
- Use a diffusion model as the "artist" that turns those signals into images.
- The LLM can be fine-tuned to produce structured outputs (scene descriptions, style directives) optimized for the diffusion model.
- This is essentially what DALL-E 3 does when integrated into ChatGPT.
- **Pros**: Best of both worlds. LLM handles reasoning, diffusion handles visual quality.
- **Cons**: System complexity. Need to design the interface between models.

### 6.3 The Unified Tokenizer Vision

The deepest connection between Chapters 1-16 and Chapter 17 is the idea that **everything is tokens**:

- **Text**: Characters -> BPE tokens (Chapter 6) -> Transformer (Chapter 5) -> Generated text.
- **Images**: Pixels -> VQ-VAE/VQ-GAN tokens (Chapter 17) -> Transformer (same architecture!) -> Generated images.

When you tokenize images with VQ-VAE, you have reduced image generation to the same sequence modeling problem that the entire course has been building toward. A GPT model does not inherently "know" whether its tokens represent words or image patches. This is the fundamental insight that makes multimodal AI possible.

Meta's **Chameleon** (2024) demonstrates this vision at scale: a 34B parameter model trained on interleaved text and image tokens using a unified vocabulary, capable of understanding and generating both modalities in any arbitrary order. Paper: [https://arxiv.org/abs/2405.09818](https://arxiv.org/abs/2405.09818)

### 6.4 Practical Recommendation for the Storyteller Project

For the LLM101n Storyteller specifically, the recommended approach is:

1. **Story generation**: Use the transformer LLM built throughout the course (Chapters 1-16).
2. **Image generation**: Use HuggingFace Diffusers with a pretrained model (FLUX.1-schnell for speed, or Stable Diffusion 3 for quality).
3. **Bridge**: Have the story LLM generate image descriptions as structured output, which are then passed as prompts to the diffusion model.
4. **Deployment**: Serve both models through the web app (Chapter 16), generating text first and illustrations on demand.

This keeps the educational focus on understanding the architecture (by studying VQ-VAE, DDPM, and DiT in depth) while being practical about the final integrated system.

---

## Summary: Key Concepts Map

```
Autoencoders                  Diffusion Models
    |                              |
    v                              v
   VAE                           DDPM
(continuous latent,          (pixel-space,
 blurry output)               1000 steps)
    |                              |
    v                              v
  VQ-VAE                        DDIM
(discrete tokens,           (faster sampling,
 codebook)                   10-50 steps)
    |                              |
    v                              v
  VQ-GAN                    Latent Diffusion
(adversarial training,      (compressed space,
 high quality)               cross-attention)
    |                              |
    +--------+    +----------------+
             |    |
             v    v
      Diffusion Transformer (DiT)
      (transformer backbone,
       scalable, unified)
             |
             v
    +--------+--------+--------+
    |        |        |        |
   SD3     FLUX   DALL-E 3  Sora
  (MMDiT,  (hybrid, (caption  (video)
   RF)     RoPE)   quality)
```

The evolution from VQ-VAE to modern diffusion transformers represents the same kind of progression seen in the text domain: from simple models to transformer-based architectures that scale reliably with compute. The final insight of this course is that **the transformer is the universal architecture** for sequence modeling, whether those sequences are words, image patches, or any other form of tokenized data.
