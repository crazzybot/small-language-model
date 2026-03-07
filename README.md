# Small Language Model

A GPT-style transformer language model that can be trained from scratch on a
folder of PDF documents and used to answer questions about their content.
Everything runs on a standard desktop CPU (or GPU if available).

---

## Architecture overview

| Component | Description |
|---|---|
| **Tokenizer** | Byte-Pair Encoding (BPE) learned from the training corpus |
| **Model** | Decoder-only transformer (GPT-2 style) with pre-norm blocks |
| **Training** | Next-token prediction, AdamW + cosine LR schedule |
| **Inference** | Temperature / top-k / nucleus sampling |
| **QA** | TF-IDF retrieval-augmented generation (RAG) |

### Model size presets

| Preset | Params | d_model | Layers | Heads | Max seq |
|--------|--------|---------|--------|-------|---------|
| `small`  | ~5 M  | 256 | 4 | 4  | 512  |
| `medium` | ~25 M | 512 | 6 | 8  | 1024 |
| `large`  | ~85 M | 768 | 8 | 12 | 1024 |

---

## Project layout

```
small-language-model/
├── src/
│   ├── tokenizer.py   # BPE tokenizer (train / encode / decode / save / load)
│   ├── model.py       # GPT transformer (ModelConfig + GPTLanguageModel)
│   ├── pdf_loader.py  # PDF extraction + text chunking
│   ├── dataset.py     # Sliding-window TextDataset + DataLoader helpers
│   ├── trainer.py     # Training loop, checkpointing, LR schedule
│   └── inference.py   # Text generation + RAG-based QA
├── train.py           # CLI: train on a folder of PDFs
├── chat.py            # CLI: interactive QA / generation
└── pyproject.toml
```

---

## Quick start

### 1. Install dependencies

```bash
uv sync
```

> **Python 3.9+** and **PyTorch 2.0+** are required.
> A CUDA GPU will speed up training significantly but is not required.

### 2. Train on your PDF documents

```bash
uv run python train.py --pdf_dir ./documents
# or via the installed script:
uv run slm-train --pdf_dir ./documents
```

This will:
1. Extract and chunk text from every `.pdf` file in `./documents`
2. Train a BPE tokenizer on the corpus
3. Train a `small` GPT model for 10 epochs
4. Save checkpoints + tokenizer to `./checkpoints/`

Key options:

```
--pdf_dir       Path to folder containing PDF files         (required)
--model_size    small | medium | large                       (default: small)
--vocab_size    BPE vocabulary size                          (default: 8000)
--seq_len       Training sequence length in tokens           (default: 256)
--epochs        Number of training epochs                    (default: 10)
--batch_size    Batch size                                   (default: 16)
--lr            Peak learning rate                           (default: 3e-4)
--output_dir    Where to save checkpoints + tokenizer        (default: checkpoints)
--chunk_size    PDF text chunk size in characters            (default: 512)
--chunk_overlap Overlap between adjacent chunks              (default: 64)
```

### 3. Chat with the model

**QA mode** — answer questions about your documents (recommended):

```bash
uv run python chat.py \
    --checkpoint checkpoints/checkpoint_best.pt \
    --tokenizer  checkpoints/tokenizer.json \
    --pdf_dir    ./documents
# or via the installed script:
uv run slm-chat --checkpoint checkpoints/checkpoint_best.pt \
    --tokenizer checkpoints/tokenizer.json --pdf_dir ./documents
```

**Generation mode** — free-form text completion:

```bash
uv run python chat.py \
    --checkpoint checkpoints/checkpoint_best.pt \
    --tokenizer  checkpoints/tokenizer.json \
    --mode gen
```

Generation options:

```
--max_tokens    Maximum new tokens to generate               (default: 200)
--temperature   Sampling temperature (lower = more focused)  (default: 0.8)
--top_k         Top-k filtering (0 = disabled)               (default: 50)
--top_p         Nucleus sampling threshold                   (default: 0.95)
--top_k_chunks  Document chunks to retrieve for QA context   (default: 3)
```

---

## How it works

### Training pipeline

```
PDF files
   │
   ▼  pdf_loader.py
Text chunks (overlapping, ~512 chars each)
   │
   ▼  tokenizer.py  (BPE.train)
Token IDs  (flat list, entire corpus)
   │
   ▼  dataset.py  (TextDataset)
(input, target) windows of length seq_len
   │
   ▼  trainer.py  (Trainer.train)
Trained GPT model  →  checkpoint_best.pt
```

### Inference pipeline (QA mode)

```
User question
      │
      ▼  TF-IDF cosine similarity  (inference.py: _retrieve)
Top-k relevant document chunks
      │
      ▼  Formatted prompt:
         "Based on the following information:
          {chunks}
          Question: {question}
          Answer:"
      │
      ▼  GPTLanguageModel.forward + sampling
Generated answer
```

---

## Tips for better results

- **More data is better.** At least 1 MB of extracted text gives meaningful
  training signal for the `small` preset.
- **Train longer.** Start with 10 epochs and increase if validation loss is
  still falling.
- **Use the `medium` preset** on a GPU for noticeably better quality.
- **Lower temperature** (e.g. `--temperature 0.5`) for more factual answers;
  higher (e.g. `0.9`) for more creative generation.
- The model answers questions by retrieving relevant passages and generating
  continuations — it works best when the answer is present verbatim or nearly
  verbatim in the training documents.

---

## Limitations

- This is a demonstration-scale model trained from scratch; it will not match
  the quality of large pre-trained models (GPT-4, Llama, etc.).
- The BPE tokenizer is trained only on the provided corpus, so out-of-domain
  text will have lower tokenization efficiency.
- QA quality depends on retrieval accuracy (TF-IDF) and on whether the training
  data contains language patterns similar to the query format.
