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
# # Lab S3, Baseline: HF Hub + Multilingual Tokenization
#
# **Goal.** Get comfortable with the Hugging Face Hub (search by task, read
# model cards), then quantify how much more expensive non-English text is to
# tokenize.
#
# **Time.** ~30 minutes.
#
# **Output you must produce.**
# - 3 model card summaries (5 lines each),
# - a comparison table of tokens-per-char across EN / FR / Wolof / Pulaar,
# - 1 paragraph on what this means for an African deployment.

# %% [markdown]
# ## 0. Setup

# %%
# %pip install tiktoken transformers huggingface_hub pandas plotly
import sys
sys.path.insert(0, ".")

import pandas as pd
import plotly.express as px

from src.tokenizer_compare import load_tiktoken, count, compare_languages, premium_vs_english
from src.hub_explore import search_by_task, summarize_card

# %% [markdown]
# ## 1. Explore the Hub by task
#
# We pick three tasks that map directly to our African use cases:
# - **text-generation** for an AIMS assistant,
# - **automatic-speech-recognition** for a Wolof voice front-end,
# - **sentence-similarity** for RAG embeddings.

# %%
top_textgen = search_by_task("text-generation", limit=5)
for m in top_textgen:
    print(m)

# %%
top_asr = search_by_task("automatic-speech-recognition", limit=5)
for m in top_asr:
    print(m)

# %%
top_sim = search_by_task("sentence-similarity", limit=5)
for m in top_sim:
    print(m)

# %% [markdown]
# ## 2. Pick one model per task and read its card
#
# Recommended picks (you may pick others):
# - text-gen: `Qwen3` (open weights)
# - ASR: `qWEN3-ASR` (multilingual)
# - sim: `sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2`

# %%
card1 = summarize_card("Qwen/Qwen3-0.6B")
print(card1["id"], "card length:", card1["length_chars"])
print(card1["head"][:800])

# %%
card2 = summarize_card("qWEN3-ASR")
print(card2["id"], "card length:", card2["length_chars"])
print(card2["head"][:800])

# %%
card3 = summarize_card("sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2")
print(card3["id"], "card length:", card3["length_chars"])
print(card3["head"][:800])

# %% [markdown]
# ## 3. TODO: write 5-line summaries
#
# For each of the three model cards above, write a 5-line summary covering:
# - intended use,
# - training data,
# - license,
# - languages covered,
# - one known limitation.

# %% [markdown]
# > YOUR SUMMARIES HERE
#
# - Qwen3: ...
# - qWEN3-ASR: ...
# - Multilingual MiniLM: ...

# %% [markdown]
# ## 4. Tokenization comparison: same content in 4 languages
#
# We use the same sentence translated into English, French, Wolof translit,
# and Pulaar translit. We tokenize each with `cl100k_base` (GPT-3.5/4) and
# count tokens.

# %%
SAMPLES = {
    "EN":     "Hello, how are you today? The course starts on Monday at AIMS Senegal.",
    "FR":     "Bonjour, comment allez-vous aujourd'hui ? Le cours commence lundi a AIMS Senegal.",
    "WOLOF":  "Asalaa maalekum, naka nga def tey ? Cours bi mooy door altine ci AIMS Senegal.",
    "PULAAR": "Mbaa danngal, no mbad-daa hannde ? Janngirde ndee fuddinte aljumaa to AIMS Senegal.",
}

encode_cl100k = load_tiktoken("cl100k_base")
counts = compare_languages(encode_cl100k, SAMPLES)

df = pd.DataFrame([
    {"lang": c.name, "chars": c.n_chars, "tokens": c.n_tokens, "tok_per_char": round(c.tokens_per_char, 3)}
    for c in counts
])
print(df.to_string(index=False))

# %% [markdown]
# ## 5. Premium relative to English

# %%
prem = premium_vs_english(counts, english_label="EN")
print("token premium vs EN:")
for lang, ratio in prem.items():
    print(f"  {lang}: {ratio:.2f}x")

# %% [markdown]
# ## 6. Plot

# %%
fig = px.bar(
    df, x="lang", y="tokens", color="lang", text="tokens",
    title="Tokens for the same content in 4 languages",
    labels={"lang": "Language", "tokens": "Token count (cl100k_base)"},
    color_discrete_sequence=["#1f77b4", "#ff7f0e", "#2ca02c", "#d62728"]
)
fig.update_traces(textposition='outside')
fig.show()

# %% [markdown]
# ## 7. TODO: interpret the numbers
#
# Write 5 lines answering:
# - which language costs the most tokens, and roughly by how much vs EN?
# - what does this imply for the cost of a Wolof RAG system at scale?
# - what does this imply for the context window (8K, 32K) when working in FR/Wolof?
# - is the ratio explained by character count, or by tokenizer granularity?
# - what would a Wolof-aware tokenizer change?

# %% [markdown]
# > YOUR INTERPRETATION HERE

# %% [markdown]
# ## 8. TODO: Inference with LiteRT-LM and Gemma 4
#
# Go to the [LiteRT-LM (Python) documentation link](https://ai.google.dev/edge/litert-lm/python?hl=fr).
#
# In this use case, you must use the **Gemma 4** model with LiteRT-LM. Build an inference use case of your choice (e.g., chat, multi-modal, tool use, etc.) taking inspiration from the provided official documentation.

# %%
# YOUR CODE HERE
import litert_lm

# 1. Initialize the engine with the Gemma 4 model
# 2. Create a conversation
# 3. Test inference with a use case of your choice
pass


# %% [markdown]
# ## What this lab proves
#
# A token is not a character and it is not a word. It is a sub-word optimized
# for the languages the tokenizer was trained on, mostly English. Non-English
# content pays a structural premium in tokens, latency, and dollars. This
# premium is the binding constraint for African deployments.
