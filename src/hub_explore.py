"""Search the Hugging Face Hub by task and parse model cards.

Uses the public API (no auth needed). Rate-limited but generous.
"""

from huggingface_hub import HfApi, ModelCard

api = HfApi()


def search_by_task(task: str, limit: int = 5, language: str = None):
    """List the top models for a given task.

    task examples: 'text-generation', 'automatic-speech-recognition',
                   'sentence-similarity', 'translation', 'token-classification'.
    Returns a list of dicts with model id, downloads, likes, tags.
    """
    filters = [task]
    if language:
        filters.append(language)
    models = api.list_models(filter=filters, limit=limit, sort="downloads")
    out = []
    for m in models:
        out.append({
            "id": m.modelId,
            "downloads": getattr(m, "downloads", None),
            "likes": getattr(m, "likes", None),
            "tags": (m.tags or [])[:6],
        })
    return out


def fetch_model_card(model_id: str) -> str:
    """Return the raw markdown text of a model card.

    Returns empty string if the card is missing.
    """
    try:
        card = ModelCard.load(model_id)
        return str(card)
    except Exception as e:
        return f"[no card found: {e}]"


def summarize_card(model_id: str, max_chars: int = 1500) -> dict:
    """Return a small structured snippet of a model card."""
    text = fetch_model_card(model_id)
    return {
        "id": model_id,
        "head": text[:max_chars],
        "length_chars": len(text),
    }
