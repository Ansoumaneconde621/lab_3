# ---
# jupyter:
#   jupytext:
#     text_representation:
#       extension: .py
#       format_name: percent
#       format_version: '1.3'
#       jupytext_version: 1.19.3
#   kernelspec:
#     display_name: .venv
#     language: python
#     name: python3
# ---

# %% [markdown]
# # Lab S3, Extension: Compare 4 Tokenizers + Cost Estimator
#
# **Goal.** Run the same 4 sentences through 4 different tokenizers
# (cl100k, o200k, Llama, multilingual-MiniLM). See which tokenizer best
# absorbs French and Wolof. Compute USD and CFA cost for a realistic monthly
# usage scenario.
#
# **Time.** ~15 minutes.

# %% [markdown]
# ## 0. Setup

# %%
import sys
sys.path.insert(0, ".")

import pandas as pd

from src.tokenizer_compare import (
    load_tiktoken, load_hf_tokenizer,
    count, cost_usd, cost_cfa,
)

# %% [markdown]
# ## 1. Load 4 tokenizers
#
# Two from `tiktoken` (OpenAI) and two from Hugging Face. The HF ones download
# small tokenizer.json files (~1-3 MB each), no full model weights needed.

# %%
TOKENIZERS = {
    "cl100k_base (GPT-3.5/4)":      load_tiktoken("cl100k_base"),
    "o200k_base (GPT-4o)":          load_tiktoken("o200k_base"),
    "Qwen3-0.6B (Meta)":             load_hf_tokenizer("Qwen/Qwen3-0.6B"),
    "mMiniLM (sentence-transformers)": load_hf_tokenizer("sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"),
}

# %% [markdown]
# Note: if `meta-llama/Llama-3.2-1B-Instruct` requires authentication, replace
# with `mistralai/Mistral-7B-v0.1` or `bigscience/bloom-560m`.

# %% [markdown]
# ## 2. Same 4 sentences as the baseline

# %%
SAMPLES = {
    "EN":     "Hello, how are you today? The course starts on Monday at AIMS Senegal.",
    "FR":     "Bonjour, comment allez-vous aujourd'hui ? Le cours commence lundi a AIMS Senegal.",
    "WOLOF":  "Asalaa maalekum, naka nga def tey ? Cours bi mooy door altine ci AIMS Senegal.",
    "PULAAR": "Mbaa danngal, no mbad-daa hannde ? Janngirde ndee fuddinte aljumaa to AIMS Senegal.",
}

# %% [markdown]
# ## 3. Build a tokenizer x language matrix

# %%
rows = []
for tok_name, tok_fn in TOKENIZERS.items():
    for lang, text in SAMPLES.items():
        c = count(tok_fn, text, tok_name)
        rows.append({
            "tokenizer": tok_name,
            "lang": lang,
            "chars": c.n_chars,
            "tokens": c.n_tokens,
            "tok_per_char": round(c.tokens_per_char, 3),
        })

df = pd.DataFrame(rows)
pivot = df.pivot(index="tokenizer", columns="lang", values="tokens")
print(pivot)

# %% [markdown]
# ## 4. Cost estimator for a realistic monthly scenario
#
# Hypothesis: an AIMS-Senegal assistant handles 5,000 student questions per
# month. Each question is ~80 chars of input + ~250 chars of output, in French.
# We estimate the bill on cl100k_base prices (representative of GPT-4o-mini):
#   input  : USD 0.15 / 1M tokens
#   output : USD 0.60 / 1M tokens

# %%
N_QUESTIONS = 5_000
INPUT_CHARS_PER_Q = 80
OUTPUT_CHARS_PER_Q = 250

PRICE_IN_USD_PER_M  = 0.15
PRICE_OUT_USD_PER_M = 0.60

enc = load_tiktoken("cl100k_base")
sample_q_fr = SAMPLES["FR"][:INPUT_CHARS_PER_Q]
sample_a_fr = SAMPLES["FR"] * 4  # crude proxy for a 250-char answer
sample_a_fr = sample_a_fr[:OUTPUT_CHARS_PER_Q]

tokens_in_per_q  = len(enc(sample_q_fr))
tokens_out_per_q = len(enc(sample_a_fr))

monthly_in  = tokens_in_per_q  * N_QUESTIONS
monthly_out = tokens_out_per_q * N_QUESTIONS

cost_in_usd  = cost_usd(monthly_in,  PRICE_IN_USD_PER_M)
cost_out_usd = cost_usd(monthly_out, PRICE_OUT_USD_PER_M)
total_usd    = cost_in_usd + cost_out_usd
total_cfa    = cost_cfa(monthly_in, PRICE_IN_USD_PER_M) + cost_cfa(monthly_out, PRICE_OUT_USD_PER_M)

print(f"input  : {monthly_in:,} tokens / month -> {cost_in_usd:.2f} USD")
print(f"output : {monthly_out:,} tokens / month -> {cost_out_usd:.2f} USD")
print(f"total  : {total_usd:.2f} USD  ~=  {total_cfa:,.0f} CFA / month")

# %% [markdown]
# ## 5. TODO: rerun the scenario in English and Wolof
#
# Repeat the cost estimate above with EN content, then with Wolof content.
# Build a tiny markdown table: language vs monthly cost.
# Comment in 3 lines: at what scale does the Wolof premium become a deal-breaker?

# %% [markdown]
# > YOUR TABLE AND COMMENT HERE
#
# | language | tokens in / Q | tokens out / Q | monthly cost USD | CFA |
# |---|---|---|---|---|
# | EN     |   |   |   |   |
# | FR     |   |   |   |   |
# | Wolof  |   |   |   |   |
#
# Interpretation:

# %% [markdown]
# ## 6. TODO: Chat Mode with LiteRT-LM CLI
#
# Build a chat mode using the LiteRT-LM model.
# Ask the model how to adapt an LLM to a new low-resource language like Wolof. Spread the interaction over 5 questions and force the model to answer question by question.
#
# For this part, you must use the CLI with MTP enabled. See the documentation here: [https://ai.google.dev/edge/litert-lm/cli?hl=fr#mtp](https://ai.google.dev/edge/litert-lm/cli?hl=fr#mtp)

# %%
# Paste the CLI command you used to launch the chat mode below.
# (You will interact with the model in your terminal, not directly in this cell)
# Example: !litert-lm-chat ...
pass


# %% [markdown]
# ## 7. Bonus: which tokenizer is most economical for Wolof?

# %%
wolof_only = df[df["lang"] == "WOLOF"].sort_values("tokens")
print(wolof_only.to_string(index=False))

# %% [markdown]
# ## What this extension proves
#
# 1. Tokenizers are not interchangeable. The same Wolof sentence can cost 2x more
#    on one tokenizer than another.
# 2. The cost premium for non-English content scales linearly with usage volume.
#    A 5,000-question/month assistant in Wolof can cost 2-3x more than the same
#    assistant in English.
# 3. Tokenizer choice is therefore a deployment decision, not just an ML detail.
