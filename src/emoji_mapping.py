# Emoji mapping utilities

# Map common emotion labels to a list of matching emoji suggestions.
# Extend this dict to match the label set used by your chosen model/dataset.

EMOTION_TO_EMOJI = {
    "joy": ["😄", "🎉", "😁"],
    "happy": ["😄", "😊", "🎉"],
    "sadness": ["😔", "😢", "💔"],
    "sad": ["😔", "😢"],
    "anger": ["😠", "😤", "👿"],
    "angry": ["😠", "😡"],
    "fear": ["😨", "😱", "😰"],
    "surprise": ["😲", "😯", "😮"],
    "disgust": ["🤢", "🤮", "😒"],
    "neutral": ["😐", "🙂"],
    "love": ["😍", "🥰", "❤️"],
    "excited": ["🤩", "🎉", "🔥"],
    # fallback
    "default": ["🙂"]
}


def map_emotion_to_emojis(emotion_label: str, top_k: int = 2):
    """Return top_k emojis for a single emotion label."""
    label = emotion_label.lower()
    if label in EMOTION_TO_EMOJI:
        return EMOTION_TO_EMOJI[label][:top_k]
    # try partial matches
    for key in EMOTION_TO_EMOJI:
        if key in label:
            return EMOTION_TO_EMOJI[key][:top_k]
    return EMOTION_TO_EMOJI["default"][:top_k]


def map_scores_to_emojis(scores, top_k: int = 2):
    """Given a list of {'label': L, 'score': S} return emojis for the highest-scoring labels.
    Expects scores to be a list of dicts as returned by transformers pipeline(return_all_scores=True).
    """
    # sort by score descending
    sorted_scores = sorted(scores, key=lambda x: x.get("score", 0), reverse=True)
    emojis = []
    taken = set()
    for item in sorted_scores[: top_k * 2]:
        label = item.get("label") or item.get("label_") or str(item)
        if label in taken:
            continue
        e = map_emotion_to_emojis(label, top_k=1)
        if e:
            emojis.extend(e)
            taken.add(label)
        if len(emojis) >= top_k:
            break
    return emojis[:top_k]
