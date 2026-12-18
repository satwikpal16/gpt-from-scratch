# 🧠 GPT From Scratch: A Character-Level Transformer in PyTorch

A minimal, readable implementation of a **Generatively Pretrained Transformer (GPT)**, built step by step and trained on the Tiny Shakespeare dataset. It follows Andrej Karpathy's lecture ["Let's build GPT: from scratch, in code, spelled out"](https://www.youtube.com/watch?v=kCc8FmEb1nY), which is based on *Attention Is All You Need* (Vaswani et al., 2017) and OpenAI's GPT-2/GPT-3.

> **Goal:** understand every line of a GPT, from raw text to self-attention to sampling, with no black-box libraries beyond PyTorch tensors and `nn` layers.

---

## 📁 Project Structure

```
gpt-from-scratch/
├── attention_walkthrough.py   # The "math trick" of self-attention in 4 versions
├── bigram.py                  # Baseline: bigram language model
├── model.py                   # Full GPT: Head → MultiHead → FFN → Block → GPT
├── train.py                   # Data pipeline, training loop, evaluation
├── generate.py                # Sample text from a trained checkpoint
├── requirements.txt
└── README.md
```

## 🚀 Quick Start

```bash
git clone <your-repo-url> && cd gpt-from-scratch
pip install -r requirements.txt

python attention_walkthrough.py      # understand the core idea (seconds)
python train.py                      # downloads Tiny Shakespeare, trains, saves gpt.pt
python generate.py --tokens 1000 --prompt "ROMEO:"
```

**No GPU?** Use a smaller model (trains on a laptop CPU in a few minutes):

```bash
python train.py --block_size 64 --batch_size 32 --n_embd 128 --n_head 4 --n_layer 4 --max_iters 3000 --eval_interval 300
```

Default config (`n_embd=384, n_head=6, n_layer=6, block_size=256`) is ~10.7M parameters and gives noticeably Shakespeare-like text on a GPU (≈ 15 min on a single modern GPU / Colab T4+).

---

## 📚 Theory

### 1. Language modeling
A language model estimates the probability of the next token given the previous ones:

`P(x₁, …, x_T) = ∏ P(xₜ | x₁, …, xₜ₋₁)`

GPT is **autoregressive**: it predicts one token, appends it to the input, and repeats. Training uses **cross-entropy loss** between the predicted distribution and the true next token. For a vocabulary of 65 characters, a random guess gives loss ≈ ln(65) ≈ 4.17, which is a handy sanity check at step 0.

### 2. Tokenization
Text must become integers. Here we use the simplest scheme: **one token per character** (65 symbols in Tiny Shakespeare). Production GPTs use subword tokenizers (BPE / tiktoken) with vocabularies of ~50k–100k, which give shorter sequences at the cost of a larger embedding table. The model code is tokenizer-agnostic.

### 3. Batching: chunks of context
We sample random windows of `block_size` characters. The target `y` is `x` shifted by one, so **one chunk yields `block_size` training examples at once** (predict char 2 from 1, char 3 from 1–2, …). This also trains the model to work with any context length from 1 to `block_size`.

### 4. Baseline: the bigram model
`bigram.py` looks up the next-token distribution from the current token only (an embedding table of size `vocab × vocab`). It produces gibberish because tokens never "talk" to earlier tokens. We need a mechanism for tokens to gather context.

### 5. The mathematical trick behind self-attention
The simplest way to let token *t* use its past is to **average** tokens 0…t. `attention_walkthrough.py` builds this in four steps:

| Version | Method | Idea |
|---|---|---|
| 1 | `for` loops | Clear but slow |
| 2 | `tril` matrix multiply | `W @ X` where `W` is a row-normalised lower-triangular matrix |
| 3 | mask + `softmax` | Set future positions to `-inf` before softmax → same weights, now *learnable* |
| 4 | **self-attention** | Weights come from the data itself via queries and keys |

### 6. Self-attention (the crux)
Each token emits three vectors:
- **Query (q):** "what am I looking for?"
- **Key (k):** "what do I contain?"
- **Value (v):** "what I'll communicate if you find me interesting."

Affinities are `q · k`; after masking and softmax they become weights that aggregate the values:

```
Attention(Q, K, V) = softmax( QKᵀ / √d_head  +  causal_mask ) · V
```

Key facts:
- **Causal mask (decoder block):** tokens from the *future* must not communicate with earlier ones, otherwise the model would just copy the answer. (Encoder blocks omit the mask.)
- **Attention is communication** between nodes in a directed graph; it has **no built-in notion of position**, so we add **positional embeddings**.
- **No communication across the batch dimension.** Batch elements are independent.
- **Self- vs cross-attention:** in self-attention q, k, v come from the same source; in cross-attention keys/values come from another (e.g. an encoder).
- **Why divide by √d_head?** Without it, dot products grow with dimension, softmax saturates to near one-hot, and gradients/diversity of attention suffer. Scaling keeps variance ≈ 1.

### 7. The Transformer block
```
x = x + MultiHeadAttention(LayerNorm(x))     # communication
x = x + FeedForward(LayerNorm(x))            # computation (per token)
```
- **Multi-head attention:** several smaller attention heads in parallel (like grouped convolutions), concatenated and projected. Different heads can learn different relationships.
- **Feed-forward network:** Linear (×4 expansion) → ReLU → Linear. Lets each token "think" about what it just gathered.
- **Residual connections:** gradients flow along an uninterrupted "highway", making deep networks trainable.
- **LayerNorm:** like BatchNorm but normalises across features of each token instead of across the batch, so there's no train/test discrepancy. We use the modern **pre-norm** arrangement.
- **Dropout:** randomly disables units during training to reduce overfitting; important once the model is scaled up.

### 8. The full GPT
```
token embedding + position embedding
        ↓
  N × Transformer Block
        ↓
      LayerNorm
        ↓
  Linear → vocab logits → softmax → sample next token
```
During generation the context is cropped to the last `block_size` tokens. **Temperature** rescales logits: <1 gives safer, more repetitive text; >1 gives more random text.

### 9. From this toy to ChatGPT
This repo is a **decoder-only pretraining** model. ChatGPT-style systems add:
1. **Scale:** billions of parameters, trillions of tokens, BPE tokenizers.
2. **Pretraining → fine-tuning:** supervised fine-tuning on assistant-style conversations.
3. **Reward modelling + RLHF (PPO)** to align outputs with human preferences.

Our model only *babbles* in the style of Shakespeare. It has no instruction-following ability, and that's exactly the pretraining stage.

---

## 🧪 Expected Results

| Model | Approx. val loss | Output quality |
|---|---|---|
| Random guess | ~4.17 | noise |
| Bigram | ~2.5 | gibberish with Shakespeare-like punctuation |
| Single attention head | ~2.4 | slightly more structure |
| Full GPT (this repo, default config) | ~1.5 | plausible play-like text with names, line breaks, archaic words |

*Numbers are approximate and depend on seed/hardware. Run it and report your own.*

## 🏋️ Extensions (exercises from the lecture)
1. **Parallel heads:** merge `Head` and `MultiHeadAttention` into one batched tensor op (see nanoGPT).
2. **Your own dataset:** song lyrics, code, Hindi text, anything. Pass `--data yourfile.txt`.
3. **Pretrain + fine-tune:** pretrain on a large corpus, then fine-tune on Shakespeare with a lower learning rate.
4. **Add a modern feature:** GELU, RoPE positional encoding, weight tying, learning-rate schedule, BPE tokenizer.

## 🙏 Credits
- Andrej Karpathy: [Let's build GPT](https://www.youtube.com/watch?v=kCc8FmEb1nY), [nanoGPT](https://github.com/karpathy/nanoGPT), [ng-video-lecture](https://github.com/karpathy/ng-video-lecture)
- Vaswani et al., [*Attention Is All You Need*](https://arxiv.org/abs/1706.03762)
- Brown et al., [*Language Models are Few-Shot Learners*](https://arxiv.org/abs/2005.14165) (GPT-3)

## 📜 License
MIT. Free to use, modify, and share.
