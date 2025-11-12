# Emotion Recognition from Text + Emoji Suggestion

Project goal
- Build a Python-based system that analyzes text for emotion and suggests matching emoji(s).
- Provide a small, runnable demo that works without heavy training (uses a simple heuristic fallback) and is easy to upgrade with a transformer model (Hugging Face) for production-quality results.

Key features
- Text -> emotion classification (pluggable model: transformer or custom).
- Emotion -> emoji mapping and top-k suggestions.
- Starter inference script and example usage.

Datasets (suggested)
- GoEmotions (Google): fine-grained emotion labels (useful for emoji suggestions). Available via Hugging Face "go_emotions" or GitHub.
- Hugging Face `emotion` dataset: smaller, but commonly used.
- You can also prepare a task-specific dataset with emoji-labeled text.

Quick start (Windows PowerShell)

1) Create virtual env and install dependencies

```powershell
python -m venv .venv; .\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

2) Run a quick demo (heuristic fallback):

```powershell
python examples\try_infer.py
```

How to replace the model
- In `src/infer.py` you can provide a `model_name` argument (Hugging Face model ID) to use `transformers.pipeline('text-classification', ...)` and map the model labels to emojis.

Next steps
- Prepare/choose dataset and run `src/train.py` (skeleton provided in repository) to fine-tune.
- Add evaluation metrics and unit tests.

License
- MIT
