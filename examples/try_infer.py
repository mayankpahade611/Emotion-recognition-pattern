from src.infer import predict_emojis

texts = [
    "I just got promoted!",
    "I failed my exam again...",
    "I'm so angry at myself right now.",
    "Wow, I didn't expect that!",
    "I love you so much ❤️",
]

for t in texts:
    print(f"Input: {t}")
    print("Suggested:", " ".join(predict_emojis(t)))
    print()
