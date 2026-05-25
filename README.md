# Lab S3: HF Hub Exploration + Multilingual Tokenization

Module 1, Session 3. **Baseline:** explore the Hugging Face Hub by task, read a
model card critically, tokenize the same sentence in English, French, Wolof
and Pulaar with `tiktoken` and compare token counts, and perform local inference
with Gemma 4 using the LiteRT-LM Python API. **Extension:** compare 4
tokenizers side by side, compute the cost premium for non-English languages,
and test a chat mode using the LiteRT-LM CLI to discuss low-resource language adaptation.

Same Raschka-style structure as `lab_s1/` and `lab_s2/`.

## What you will produce

1. A short markdown summary of 3 model cards (one per task: text-gen, ASR, embed).
2. A comparison table: tokens-per-character for EN / FR / Wolof / Pulaar with `cl100k_base`.
3. An inference use case with Gemma 4 using the LiteRT-LM Python API.
4. (Bonus) A 4-tokenizer comparison + estimated USD/CFA cost per 1M chars.
5. (Bonus) A CLI chat interaction with LiteRT-LM to adapt an LLM for Wolof.

## Time budget

- Baseline: 30 min.
- Extension: +15 min.

## Layout

```
lab_s3/
├── README.md
├── requirements.txt
├── src/
│   ├── tokenizer_compare.py   tokenize + count + cost helpers
│   └── hub_explore.py         HF Hub list-by-task + model card parser
├── 01_baseline.py             main lab (jupytext)
├── 02_extension.py            multi-tokenizer + cost analysis
└── solutions/
    └── SOLUTIONS.md
```

## Setup

```bash
cd labs/lab_s3
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

No GPU, no large download. `tiktoken` ships its tokenizers as small binary blobs.
HF Hub queries use the public API (no auth needed for public models).

## Run

```bash
jupytext --to ipynb 01_baseline.py
jupyter notebook 01_baseline.ipynb
```

## Deliverable

Push to GitHub Classroom: `lab-s3-tokenization/` containing:
- the completed notebook,
- the comparison table (CSV or markdown),
- 3 model card summaries (5 lines each),
- the LiteRT-LM inference script / notebook cells,
- the cost premium calculation (extension),
- the LiteRT-LM CLI chat command and output (extension).

## What this lab proves

A French phrase costs ~1.5x more tokens than its English equivalent on `cl100k_base`.
Wolof and Pulaar typically cost 2-3x more. This is invisible to most students until
they see it on a calculator. It directly informs Module 2 decisions (RAG corpus
size, fine-tuning data preparation, deployment cost in CFA).
