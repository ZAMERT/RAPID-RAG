"""
Embedding model with optional persistent caching.
Usage:
    # Option 1: Load fresh every time (default behavior)
    model = get_embedding_model()

    # Option 2: Preload once, reuse everywhere
    preload_embedding_model()          # call once at startup
    model = get_embedding_model()      # instant, no reload
    model = get_embedding_model()      # instant, no reload

    # Option 3: Release memory when done
    release_embedding_model()
"""

from .embeddings import DEFAULT_EMBEDDING_MODEL, load_embedding_model

_cached_model = None
_cached_model_name = None


def preload_embedding_model(model_name: str = DEFAULT_EMBEDDING_MODEL):
    """Load model into memory and keep it. Call once at startup."""
    global _cached_model, _cached_model_name
    if _cached_model is None or _cached_model_name != model_name:
        print(f"[EmbeddingCache] Preloading {model_name}...")
        _cached_model = load_embedding_model(model_name)
        _cached_model_name = model_name
        print("[EmbeddingCache] Model loaded and cached.")
    else:
        print("[EmbeddingCache] Model already loaded.")
    return _cached_model


def get_embedding_model(model_name: str = DEFAULT_EMBEDDING_MODEL):
    """Get model — returns cached version if preloaded, otherwise loads fresh."""
    global _cached_model, _cached_model_name
    if _cached_model is not None and _cached_model_name == model_name:
        return _cached_model
    return load_embedding_model(model_name)


def release_embedding_model():
    """Release cached model from memory."""
    global _cached_model, _cached_model_name
    _cached_model = None
    _cached_model_name = None
    print("[EmbeddingCache] Model released.")