# Chapter 06: Tokenization

Research document for the LLM101n course recreation, covering tokenization -- the process of converting raw text into the integer sequences that language models actually consume.

---

## Table of Contents

1. [Core Concepts](#1-core-concepts)
2. [Tokenizer Implementations](#2-tokenizer-implementations)
3. [GPT-2 vs GPT-4 Tokenizer Differences](#3-gpt-2-vs-gpt-4-tokenizer-differences)
4. [Common Pitfalls](#4-common-pitfalls)
5. [Key Resources](#5-key-resources)

---

## 1. Core Concepts

### 1.1 What Tokenization Is and Why It Matters

Language models do not operate on raw text. They operate on sequences of integers (tokens). Tokenization is the process of converting a string of text into a sequence of token IDs, and converting token IDs back into text. Every LLM has a tokenizer as a completely separate preprocessing stage with its own training data, training algorithm, and vocabulary.

A tokenizer implements two core functions:

- **`encode(string) -> list[int]`**: Converts a text string into a sequence of token IDs.
- **`decode(list[int]) -> string`**: Converts a sequence of token IDs back into a text string.

Tokenization matters because it is the interface between human-readable text and the model's numerical computation. The tokenizer determines:

- **Vocabulary size**: How many unique tokens the model must learn embeddings for (directly affects model size).
- **Sequence length**: How many tokens a given text becomes (affects context window utilization and computational cost).
- **What the model "sees"**: Token boundaries determine the atomic units the model reasons about. The model cannot look inside a token -- it treats each token as an indivisible unit.

Many surprising LLM behaviors trace directly back to tokenization decisions, not model architecture. As Karpathy emphasizes in his lecture, tokenization is "at the heart of much weirdness of LLMs."

### 1.2 Character-Level vs Word-Level vs Subword Tokenization

There are three main approaches to tokenization, each with trade-offs:

**Character-level tokenization** splits text into individual characters. The vocabulary is tiny (roughly 256 for byte-level, or a few thousand for Unicode characters), but sequences become extremely long. A sentence of 10 words might become 50+ tokens. This wastes the model's limited context window and makes it hard to learn long-range dependencies.

**Word-level tokenization** splits on whitespace and punctuation. The vocabulary is enormous (hundreds of thousands of distinct words in English alone, more when considering other languages, misspellings, and neologisms). Any word not in the vocabulary becomes an `[UNK]` token, losing information. Morphological variants like "run", "running", "runs" get unrelated token IDs despite shared meaning.

**Subword tokenization** (the approach used by all modern LLMs) strikes a balance. Common words like "the" or "and" get their own tokens, while rarer words are broken into meaningful subword pieces. For example, "tokenization" might become `["token", "ization"]`. This gives a manageable vocabulary size (typically 32K-200K tokens) while maintaining the ability to represent any text without `[UNK]` tokens.

The dominant subword algorithm in modern LLMs is **Byte Pair Encoding (BPE)**.

### 1.3 The BPE Algorithm, Step by Step

BPE was originally a data compression algorithm described by Philip Gage in 1994 ("A New Algorithm for Data Compression", C Users Journal). It was adapted for NLP tokenization by Sennrich, Haddow, and Birch in 2016, and then extended to byte-level BPE in the GPT-2 paper (Radford et al., 2019).

**Training the tokenizer (building the vocabulary):**

1. **Start with bytes.** Convert all training text to UTF-8 bytes. The initial vocabulary is the 256 possible byte values (0x00 through 0xFF). Every possible text can already be represented as a sequence of these 256 base tokens, just very inefficiently.

2. **Count byte pair frequencies.** Scan through the entire training corpus and count how often each pair of adjacent tokens appears. For example, if the bytes for "th" appear next to each other 50,000 times, that pair has frequency 50,000.

3. **Merge the most frequent pair.** Take the most frequent pair and create a new token for it. Assign it the next available ID (256 for the first merge, 257 for the second, etc.). Replace every occurrence of this pair in the corpus with the new single token.

4. **Repeat.** Go back to step 2 with the updated corpus. Count pair frequencies again (now including the new merged token), find the most frequent pair, merge it, and continue.

5. **Stop when done.** Continue merging until you reach a desired vocabulary size. If you want a vocabulary of 50,257 tokens (like GPT-2), you perform 50,257 - 256 = 50,001 merges (subtracting the 256 base byte tokens, plus one special token).

The output of training is an ordered list of merge rules: `(token_a, token_b) -> new_token`. This ordered list fully defines the tokenizer.

**Encoding (text to tokens):**

1. Convert the input string to UTF-8 bytes.
2. Apply the merge rules in order: scan for the highest-priority merge pair, replace all occurrences, then move to the next merge rule.
3. The final byte/token sequence after all applicable merges is the encoded output.

**Decoding (tokens to text):**

1. For each token ID, look up its byte representation (base tokens map to single bytes; merged tokens map to the concatenation of their component bytes).
2. Concatenate all bytes.
3. Decode the resulting byte sequence as UTF-8.

### 1.4 How BPE Builds Vocabulary

The beauty of BPE is that vocabulary construction is driven entirely by the statistics of the training corpus. Common character sequences get merged first, so the vocabulary naturally captures:

- Very frequent words as single tokens (e.g., "the", "and", "is").
- Common subword units (e.g., "ing", "tion", "pre", "un").
- Common character bigrams and trigrams.
- Frequent whitespace patterns (e.g., four-space indentation from code).

Rarer words are decomposed into these common pieces. The word "counterintuitively" might be split as `["counter", "intuit", "ively"]`, while each of those fragments is reused across many other words.

The vocabulary size is a hyperparameter that represents a trade-off:
- **Smaller vocabulary** (e.g., 32K): Longer sequences, more compute per text, but smaller embedding table.
- **Larger vocabulary** (e.g., 200K): Shorter sequences, more efficient context usage, but larger embedding table and potentially under-trained rare tokens.

### 1.5 Unicode, UTF-8, and Byte-Level Representations

Modern tokenizers operate at the byte level, which requires understanding the text encoding stack:

**Unicode** is a standard that assigns a unique number (code point) to every character across all writing systems. There are over 150,000 characters defined in Unicode. For example: `A` is U+0041, the emoji `(heart)` is U+2764.

**UTF-8** is a variable-length encoding that converts Unicode code points to bytes:
- ASCII characters (U+0000 to U+007F): 1 byte.
- Latin/Greek/Cyrillic (U+0080 to U+07FF): 2 bytes.
- CJK characters, most emoji (U+0800 to U+FFFF): 3 bytes.
- Supplementary characters, some emoji (U+10000 to U+10FFFF): 4 bytes.

**Byte-level BPE** (as used in GPT-2 and all successors) operates on the raw UTF-8 byte stream. This has a critical advantage: the base vocabulary of 256 bytes can represent any text in any language, including emoji, code, and binary data. There is no need for an `[UNK]` token because every possible input can be decomposed into bytes.

This means a Chinese character that is 3 UTF-8 bytes starts as 3 separate tokens and may be merged into fewer tokens (or a single token) if it appears frequently enough in the training data. Languages with multi-byte characters inherently require more tokens per character, which is one source of multilingual inefficiency.

### 1.6 Special Tokens

Beyond the vocabulary learned by BPE, tokenizers include **special tokens** -- tokens with reserved IDs and specific semantic meanings that are not derived from text patterns:

| Token | Full Name | Purpose |
|-------|-----------|---------|
| `<\|endoftext\|>` or `<EOS>` | End of Sequence | Signals the end of a document or conversation turn. The model learns to stop generating when it produces this token. |
| `<BOS>` | Beginning of Sequence | Marks the start of a new text. Helps the model recognize where new content begins. |
| `<PAD>` | Padding | Used to pad shorter sequences to a uniform length in batches. Ignored by attention masks during training. |
| `<UNK>` | Unknown | Represents tokens not in the vocabulary. Rare in byte-level BPE since all bytes are in the vocabulary, but common in older word-level tokenizers. |
| `<\|im_start\|>` / `<\|im_end\|>` | Image/Instruction markers | Used in chat-formatted models (like GPT-4) to delineate system messages, user turns, and assistant responses. |

Special tokens are typically added to the vocabulary after BPE training. They are matched exactly (not via BPE merges) and handled separately in the encode/decode logic. Care must be taken to not accidentally tokenize special token strings from untrusted user input -- minbPE and tiktoken both support an explicit allowlist for this.

### 1.7 The minBPE Concept

[minBPE](https://github.com/karpathy/minbpe) is Karpathy's educational implementation of byte-level BPE, designed as a companion to his tokenizer lecture video. It provides three tokenizer classes of increasing complexity:

1. **`BasicTokenizer`**: The simplest possible BPE implementation. Operates directly on raw UTF-8 bytes with no preprocessing. Implements `train()`, `encode()`, and `decode()` in ~100 lines of clean Python. Ideal for understanding the core algorithm.

2. **`RegexTokenizer`**: Adds a regex-based pre-tokenization step that splits input text by category (letters, numbers, punctuation, whitespace) before applying BPE. This prevents merges across category boundaries -- for example, a number and a letter will never be merged into a single token. This is the technique introduced in GPT-2 and still used through GPT-4.

3. **`GPT4Tokenizer`**: A wrapper around `RegexTokenizer` that loads the actual GPT-4 merge rules from tiktoken, reproducing GPT-4's exact tokenization behavior. Demonstrates that if you train `RegexTokenizer` on a large enough dataset with 100K vocabulary, you get GPT-4's tokenizer.

The repository includes guided exercises that progress from implementing `BasicTokenizer` from scratch, to converting it into `RegexTokenizer`, to verifying it matches tiktoken's output, to optionally adding special token handling and exploring SentencePiece.

---

## 2. Tokenizer Implementations

### 2.1 tiktoken (OpenAI)

- **Repository**: [https://github.com/openai/tiktoken](https://github.com/openai/tiktoken)
- **Language**: Rust core with Python bindings
- **Install**: `pip install tiktoken`

tiktoken is OpenAI's official BPE tokenizer library. It is 3-6x faster than comparable open-source tokenizers. It provides the exact tokenization used by all OpenAI models.

Key encodings:

| Encoding | Vocabulary Size | Used By |
|----------|----------------|---------|
| `r50k_base` | 50,257 | GPT-2, early GPT-3 |
| `p50k_base` | 50,281 | Codex, text-davinci-002/003 |
| `cl100k_base` | 100,258 | GPT-3.5-Turbo, GPT-4 |
| `o200k_base` | ~200,000 | GPT-4o, o1, GPT-4.1 |

```python
import tiktoken

# Get encoding for a specific model
enc = tiktoken.encoding_for_model("gpt-4")  # returns cl100k_base
tokens = enc.encode("Hello, world!")
text = enc.decode(tokens)

# Or use a specific encoding directly
enc = tiktoken.get_encoding("cl100k_base")
```

### 2.2 SentencePiece (Google)

- **Repository**: [https://github.com/google/sentencepiece](https://github.com/google/sentencepiece)
- **Language**: C++ with Python bindings
- **Install**: `pip install sentencepiece`

SentencePiece is Google's language-independent tokenizer. Unlike tiktoken which only implements BPE, SentencePiece supports multiple algorithms:

- **BPE** (byte pair encoding)
- **Unigram** (unigram language model, the default) -- an alternative subword algorithm that starts with a large vocabulary and iteratively prunes it.
- **Character** and **Word** models

Key differences from tiktoken:

- Operates on **Unicode code points** rather than UTF-8 bytes (though it can be configured for byte-level operation).
- Treats the input as a raw stream -- **no pre-tokenization** or language-specific preprocessing required.
- Applies **Unicode NFKC normalization** by default.
- Specifies the **final vocabulary size** directly (rather than number of merges).
- Used by **Llama**, **Mistral**, **T5**, and many other non-OpenAI models.

```python
import sentencepiece as spm

# Train a new model
spm.SentencePieceTrainer.train(
    input='data.txt',
    model_prefix='mymodel',
    vocab_size=32000,
    model_type='bpe'
)

# Load and use
sp = spm.SentencePieceProcessor(model_file='mymodel.model')
tokens = sp.encode("Hello, world!", out_type=int)
text = sp.decode(tokens)
```

### 2.3 HuggingFace Tokenizers

- **Repository**: [https://github.com/huggingface/tokenizers](https://github.com/huggingface/tokenizers)
- **Language**: Rust core with Python, Node.js, and Ruby bindings
- **Install**: `pip install tokenizers`

HuggingFace's tokenizers library is a high-performance, modular tokenization framework. It can tokenize 1 GB of text in under 20 seconds.

Supports multiple algorithms:
- **BPE** (as in GPT-2)
- **WordPiece** (as in BERT)
- **Unigram** (as in SentencePiece)

The library uses a pipeline architecture: Normalizer -> Pre-tokenizer -> Model -> Post-processor -> Decoder. Each stage is independently configurable.

```python
from tokenizers import Tokenizer
from tokenizers.models import BPE
from tokenizers.trainers import BpeTrainer
from tokenizers.pre_tokenizers import ByteLevel

tokenizer = Tokenizer(BPE())
tokenizer.pre_tokenizer = ByteLevel()
trainer = BpeTrainer(vocab_size=50000, special_tokens=["<pad>", "<eos>"])
tokenizer.train(["data.txt"], trainer)

output = tokenizer.encode("Hello, world!")
print(output.ids)
print(output.tokens)
```

### 2.4 Comparison Summary

| Feature | tiktoken | SentencePiece | HuggingFace Tokenizers |
|---------|----------|---------------|----------------------|
| Algorithms | BPE only | BPE, Unigram, Char, Word | BPE, WordPiece, Unigram |
| Core language | Rust | C++ | Rust |
| Operates on | UTF-8 bytes | Unicode code points (configurable) | Configurable |
| Pre-tokenization | Regex-based | None (raw stream) | Modular pipeline |
| Primary users | OpenAI models | Llama, Mistral, T5 | BERT, many HF models |
| Training support | No (inference only) | Yes | Yes |

---

## 3. GPT-2 vs GPT-4 Tokenizer Differences

The GPT-2 and GPT-4 tokenizers are both byte-level BPE but differ substantially in vocabulary size, regex patterns, and design decisions.

### 3.1 Vocabulary Size

| Model | Encoding | Vocab Size | Merges |
|-------|----------|-----------|--------|
| GPT-2 | `r50k_base` | 50,257 | 50,000 |
| GPT-4 | `cl100k_base` | 100,258 | 100,000 |
| GPT-4o | `o200k_base` | ~200,000 | ~200,000 |

The doubled vocabulary of GPT-4 means text is encoded into roughly **half as many tokens** compared to GPT-2. This effectively doubles the usable context window for the same sequence length limit.

### 3.2 Regex Pre-tokenization Patterns

The regex pattern determines how text is split before BPE merges are applied. Merges never cross regex split boundaries.

**GPT-2 pattern** (`r50k_base`):
```
'(?:[sdmt]|ll|ve|re)| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+
```

**GPT-4 pattern** (`cl100k_base`):
```
(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}{1,3}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+
```

### 3.3 Key Differences in the Patterns

**Case-insensitive contractions**: GPT-4 uses `(?i:...)` for case-insensitive matching of contractions like `'s`, `'t`, `'re`. GPT-2 is case-sensitive, so `'S` at the start of a sentence is handled differently than `'s`.

**Number handling**: GPT-4 limits number groups to 1-3 digits (`\p{N}{1,3}`), preventing long numbers like "123456789" from becoming a single token. GPT-2 allows arbitrarily long number sequences to be a single pre-token. This change helps with arithmetic -- individual digit groups are more regular.

**Whitespace handling**: GPT-4 merges consecutive whitespace much more aggressively. In GPT-2, four spaces of Python indentation are four separate tokens. In GPT-4, common whitespace patterns (like 4-space or 2-space indentation) become single tokens, making code representation far more efficient.

**Preceding characters**: In GPT-4, not only a space but also a tab or punctuation character can precede a letter sequence, allowing tokens like `\tdef` or `.py` to form.

### 3.4 Practical Impact

```
Input: "    for i in range(10):"

GPT-2 tokens: [" ", " ", " ", " ", "for", " i", " in", " range", "(", "10", "):", ]
GPT-4 tokens: ["    ", "for", " i", " in", " range", "(", "10", "):"]
```

The GPT-4 tokenizer encodes the same text in significantly fewer tokens, especially for:
- Python code (better whitespace handling)
- Non-English text (larger vocabulary captures more multilingual subwords)
- Numbers (more consistent 1-3 digit grouping)

### 3.5 GPT-4o and o200k_base

GPT-4o introduced a further jump to ~200K vocabulary tokens. Key improvements:
- Substantially better multilingual efficiency (up to 4x for some languages like Malayalam, and ~77-79% reduction in token counts for languages like Telugu and Kannada).
- More efficient encoding overall, reducing API costs and latency.
- Same byte-level BPE methodology with a larger merge table.

---

## 4. Common Pitfalls

### 4.1 The Strawberry Problem (Character-Level Reasoning)

LLMs notoriously fail at questions like "How many r's are in strawberry?" The answer is 3, but many models say 2.

The root cause is tokenization. "strawberry" is typically tokenized as `["straw", "berry"]` or `["str", "aw", "berry"]`. The model never sees individual characters -- it sees tokens. When asked to count the letter "r", it must somehow reason about characters that are hidden inside token boundaries. The "r" letters are distributed across different tokens, making them invisible as individual units.

This is not a reasoning failure -- it is a representation failure. The model literally does not have access to character-level information unless it has been specifically trained to decompose tokens.

### 4.2 Arithmetic and Number Tokenization

Numbers are tokenized inconsistently, which causes arithmetic difficulties:

- The number `380` might be a single token, while `381` might be split into `["38", "1"]`.
- `1000` might be one token, but `1001` could be `["100", "1"]`.
- Large numbers are split into arbitrary chunks: `8743` could be `["87", "43"]` or `["8", "743"]`.

This means the model must learn addition and multiplication not just as abstract operations, but separately for every possible tokenization pattern of the operands. It effectively has to memorize arithmetic for each token combination rather than learning a general algorithm.

GPT-4's regex change limiting numbers to 1-3 digit groups partially helps by making the splitting more regular, but the fundamental problem remains.

### 4.3 Whitespace Weirdness

Different whitespace patterns produce different tokenizations:

- A single space might be part of the next word token (`" hello"`).
- Two spaces might be two separate tokens.
- A tab vs four spaces represent entirely different token sequences.
- Trailing whitespace at the end of a prompt can change model behavior because it changes the token context.

This affects:
- **Code generation**: Models may generate inconsistent indentation because different indentation styles have different tokenizations.
- **Prompt engineering**: Adding or removing a trailing space from a prompt can noticeably change output.
- **Structured output**: JSON formatting with different whitespace is seen as fundamentally different by the model.

### 4.4 Multilingual Inefficiency

Tokenizers trained predominantly on English text are biased toward English:

- An English word might be a single token, while its Chinese translation could be 3-5 tokens (one per UTF-8 byte of each character, or slightly better if common characters were merged).
- Korean text, which uses complex syllable blocks, can be extremely fragmented.
- Arabic, Hebrew, and other right-to-left scripts may be poorly represented.

This has real consequences:
- **Reduced effective context window**: The same content in Hindi might use 3x more tokens than in English, meaning the model can process 3x less Hindi text in a single prompt.
- **Higher cost**: API pricing is per-token, so non-English users pay more for equivalent content.
- **Lower quality**: More tokens means more generation steps and more opportunities for errors.

GPT-4o's `o200k_base` tokenizer significantly improved multilingual efficiency, but the bias toward English (the dominant language in training data) persists to some degree in all current tokenizers.

### 4.5 Glitch Tokens and SolidGoldMagikarp

One of the most fascinating tokenization pitfalls involves **glitch tokens** -- tokens that exist in the vocabulary but were barely seen during model training. The most famous example is "SolidGoldMagikarp", a Reddit username that appeared frequently in the tokenizer training data (from the r/counting subreddit) but was filtered out of the LLM training data.

The result: GPT models had a token for "SolidGoldMagikarp" but its embedding was essentially random (barely trained). When prompted with this token, the model produced bizarre, incoherent, or completely unrelated outputs -- for example, responding as if the input were the word "distribute."

Research has found up to thousands of such under-trained tokens across popular LLMs. These glitch tokens represent a mismatch between the tokenizer's vocabulary and the model's training data -- a reminder that the tokenizer and the model are separate systems that must be kept in alignment.

Reference: "Fishing for Magikarp: Automatically Detecting Under-trained Tokens in Large Language Models" ([arXiv:2405.05417](https://arxiv.org/abs/2405.05417))

### 4.6 Security Vulnerabilities

Tokenization introduces several security concerns:

**Prompt injection via tokenization confusion**: Adversarial inputs can exploit the gap between how humans read text and how the tokenizer splits it. Unicode homoglyphs, invisible characters, and non-standard encodings can be used to craft text that looks innocuous to human reviewers but tokenizes into something malicious.

**Noncanonical tokenization attacks**: Recent research shows that the same text can sometimes be tokenized in multiple valid ways. Adversarial retokenization can bypass safety filters by producing different token sequences for semantically identical text. This undermines safety mechanisms that operate at the token level.

**Special token injection**: If user input is not properly sanitized, an attacker could inject special token strings (like `<|endoftext|>`) to manipulate model behavior -- for instance, making the model think a conversation has ended and a new system prompt has begun.

Reference: "Adversarial Tokenization" (Geh et al., ACL 2025) -- [https://starai.cs.ucla.edu/papers/GehACL25.pdf](https://starai.cs.ucla.edu/papers/GehACL25.pdf)

---

## 5. Key Resources

### 5.1 Primary Video Lecture

- **"Let's build the GPT Tokenizer" by Andrej Karpathy** (2h 13m)
  - YouTube: [https://www.youtube.com/watch?v=zduSFxRajkE](https://www.youtube.com/watch?v=zduSFxRajkE)
  - Published February 2024. Builds a BPE tokenizer from scratch, explains the GPT-2 and GPT-4 tokenizers, covers Unicode/UTF-8, discusses many pitfalls, and demonstrates minbpe.
  - Companion blog post by Simon Willison: [https://simonwillison.net/2024/Feb/20/lets-build-the-gpt-tokenizer/](https://simonwillison.net/2024/Feb/20/lets-build-the-gpt-tokenizer/)
  - fast.ai detailed notes: [https://www.fast.ai/posts/2025-10-16-karpathy-tokenizers.html](https://www.fast.ai/posts/2025-10-16-karpathy-tokenizers.html)

### 5.2 Code Repositories

- **minbpe** (Karpathy's educational BPE implementation):
  [https://github.com/karpathy/minbpe](https://github.com/karpathy/minbpe)
  - Includes `BasicTokenizer`, `RegexTokenizer`, and `GPT4Tokenizer`.
  - Exercises: [https://github.com/karpathy/minbpe/blob/master/exercise.md](https://github.com/karpathy/minbpe/blob/master/exercise.md)
  - Lecture notes: [https://github.com/karpathy/minbpe/blob/master/lecture.md](https://github.com/karpathy/minbpe/blob/master/lecture.md)

- **tiktoken** (OpenAI's production tokenizer):
  [https://github.com/openai/tiktoken](https://github.com/openai/tiktoken)

- **SentencePiece** (Google's tokenizer):
  [https://github.com/google/sentencepiece](https://github.com/google/sentencepiece)

- **HuggingFace Tokenizers**:
  [https://github.com/huggingface/tokenizers](https://github.com/huggingface/tokenizers)

- **GPT-2 original code** (OpenAI):
  [https://github.com/openai/gpt-2](https://github.com/openai/gpt-2)

### 5.3 Papers

- **Gage, 1994** -- "A New Algorithm for Data Compression" (the original BPE paper):
  [https://www.derczynski.com/papers/archive/BPE_Gage.pdf](https://www.derczynski.com/papers/archive/BPE_Gage.pdf)

- **Sennrich, Haddow, Birch, 2016** -- "Neural Machine Translation of Rare Words with Subword Units" (BPE for NLP):
  [https://arxiv.org/abs/1508.07909](https://arxiv.org/abs/1508.07909)
  ACL Anthology: [https://aclanthology.org/P16-1162/](https://aclanthology.org/P16-1162/)

- **Radford et al., 2019** -- "Language Models are Unsupervised Multitask Learners" (GPT-2 paper, introduces byte-level BPE):
  [https://cdn.openai.com/better-language-models/language_models_are_unsupervised_multitask_learners.pdf](https://cdn.openai.com/better-language-models/language_models_are_unsupervised_multitask_learners.pdf)

- **"Fishing for Magikarp: Automatically Detecting Under-trained Tokens in Large Language Models"** (glitch tokens):
  [https://arxiv.org/abs/2405.05417](https://arxiv.org/abs/2405.05417)

- **"Tokenization counts: the impact of tokenization on arithmetic in frontier LLMs"** (arithmetic issues):
  [https://arxiv.org/abs/2402.14903](https://arxiv.org/abs/2402.14903)

### 5.4 Interactive Tools

- **Tiktokenizer** -- Interactive OpenAI tokenizer visualizer (shows token boundaries, counts, and costs):
  [https://tiktokenizer.vercel.app](https://tiktokenizer.vercel.app)
  Source: [https://github.com/dqbd/tiktokenizer](https://github.com/dqbd/tiktokenizer)

- **OpenAI Tokenizer** -- Official OpenAI tokenizer tool:
  [https://platform.openai.com/tokenizer](https://platform.openai.com/tokenizer)

- **HuggingFace Tokenizer Summary** -- Overview of tokenization approaches:
  [https://huggingface.co/docs/transformers/en/tokenizer_summary](https://huggingface.co/docs/transformers/en/tokenizer_summary)

- **HuggingFace LLM Course -- BPE Tokenization**:
  [https://huggingface.co/learn/llm-course/en/chapter6/5](https://huggingface.co/learn/llm-course/en/chapter6/5)

### 5.5 Supplementary Articles and Blog Posts

- **Sebastian Raschka** -- "Implementing A Byte Pair Encoding (BPE) Tokenizer From Scratch":
  [https://sebastianraschka.com/blog/2025/bpe-from-scratch.html](https://sebastianraschka.com/blog/2025/bpe-from-scratch.html)

- **Wikipedia** -- Byte-pair encoding:
  [https://en.wikipedia.org/wiki/Byte-pair_encoding](https://en.wikipedia.org/wiki/Byte-pair_encoding)

- **LessWrong** -- "SolidGoldMagikarp III: Glitch token archaeology":
  [https://www.lesswrong.com/posts/8viQEp8KBg2QSW4Yc/solidgoldmagikarp-iii-glitch-token-archaeology](https://www.lesswrong.com/posts/8viQEp8KBg2QSW4Yc/solidgoldmagikarp-iii-glitch-token-archaeology)

### 5.6 Suggested Learning Path

1. Watch Karpathy's "Let's build the GPT Tokenizer" video in full.
2. Read the minbpe README and lecture notes.
3. Complete the minbpe exercises (implement BasicTokenizer, then RegexTokenizer).
4. Experiment with tiktokenizer.vercel.app to build intuition for how different models tokenize text.
5. Read the Sennrich et al. 2016 paper for the theoretical foundation.
6. Explore tiktoken's source code to understand production implementation.
7. Compare SentencePiece's approach (used by Llama/Mistral) with tiktoken's approach (used by GPT).
