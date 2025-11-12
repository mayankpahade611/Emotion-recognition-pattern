"""Inference utilities for emotion -> emoji suggestion.

Usage:
- Use the heuristic fallback without installing heavy models by default.
- To use a Hugging Face model, pass `model_name` to `predict_emojis`.

Example:
from src.infer import predict_emojis
print(predict_emojis("I just got promoted!"))
"""
from typing import List, Optional

from src.emoji_mapping import map_emotion_to_emojis, map_scores_to_emojis

# Lazy import transformers to avoid heavy dependency if user only uses heuristic

def _heuristic_emotion(text: str) -> str:
    """Simple keyword-based heuristic for quick demo/fallback.
    Not production quality—use a trained model for best results.
    """
    t = text.lower()
    if any(w in t for w in ["promot", "congrat", "won", "great", "awesome", "yay", "celebr"]):
        return "joy"
    if any(w in t for w in ["sad", "unhappy", "depres", "mourn", "sorrow", "failed"]):
        return "sadness"
    if any(w in t for w in ["angry", "furious", "annoyed", "mad", "hate", "idiot"]):
        return "anger"
    if any(w in t for w in ["scared", "afraid", "terrifi", "panic", "nervous", "anxious"]):
        return "fear"
    if any(w in t for w in ["love", "in love", "adore", "miss you", "heart"]):
        return "love"
    if any(w in t for w in ["surpris", "wow", "unexpected", "shocked"]):
        return "surprise"
    if any(w in t for w in ["disgust", "gross", "yuck", "sick"]):
        return "disgust"
    return "neutral"


def _load_pipeline(model_name: Optional[str]):
    if not model_name:
        return None
    try:
        from transformers import pipeline
    except Exception as e:
        print("transformers not installed or failed to import:", e)
        return None
    try:
        return pipeline("text-classification", model=model_name, return_all_scores=True)
    except Exception as e:
        print("Failed to load model pipeline:", e)
        return None


def predict_emojis(text: str, model_name: Optional[str] = None, top_k: int = 2) -> List[str]:
    """Return a list of emoji suggestions for input `text`.
    If `model_name` is provided and pipeline loads successfully, use model predictions; otherwise fallback to heuristic.
    """
    pipe = _load_pipeline(model_name)
    if pipe:
        try:
            res = pipe(text)
            # res is a list (one entry per input), each entry a list of {label, score}
            if isinstance(res, list) and len(res) > 0:
                scores = res[0]
                return map_scores_to_emojis(scores, top_k=top_k)
        except Exception as e:
            print("Model pipeline failed during inference, falling back to heuristic:", e)
    # heuristic
    emo = _heuristic_emotion(text)
    return map_emotion_to_emojis(emo, top_k)


if __name__ == "__main__":
    # quick manual test when running the module
    examples = [
        "I just got promoted!",
        "I failed my exam again...",
        "I can't believe this happened, I'm so angry",
        "This is the best day ever!!!",
    ]
    for e in examples:
        print(e, "->", predict_emojis(e))
