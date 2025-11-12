Data notes

Suggested datasets:
- go_emotions (Google) — fine-grained emotion labels. Available on Hugging Face or as raw dataset.
- emotion (Hugging Face) — smaller dataset with emotion labels.

Preprocessing tips:
- Normalize text (lowercase, strip), but keep emoticons/emojis if you plan to learn emoji mapping.
- Balance classes or use class weights when training if dataset is imbalanced.
- Consider subword tokenization via the chosen model's tokenizer.
