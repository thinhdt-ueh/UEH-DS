"""One-off generator for ML-focused sample datasets (text + basket)."""

import numpy as np
import pandas as pd
from pathlib import Path

OUT = Path(__file__).resolve().parent.parent / "sample_data"
OUT.mkdir(exist_ok=True)
rng = np.random.default_rng(11)

# Text reviews sample — for LDA topic modeling. Three latent topics: service
# quality, pricing/value, product features.
topic_vocab = {
    "service": ["staff", "service", "friendly", "helpful", "support", "response", "wait", "queue", "rude", "polite"],
    "pricing": ["price", "expensive", "cheap", "value", "cost", "discount", "affordable", "overpriced", "budget", "fee"],
    "features": ["feature", "design", "quality", "durable", "performance", "battery", "screen", "fast", "innovative", "reliable"],
}
templates = [
    "The {a} was {b} and {c}, overall a {d} experience.",
    "I found the {a} quite {b}, though {c} could be better.",
    "Really {b} {a}, especially compared to {c}.",
    "Customer feedback mentioned {a}, {b}, and {c} repeatedly.",
]
rows = []
for i in range(300):
    topic = rng.choice(list(topic_vocab.keys()), p=[0.4, 0.3, 0.3])
    words = rng.choice(topic_vocab[topic], size=6, replace=False)
    # mix in a couple of words from a secondary topic occasionally
    if rng.random() < 0.3:
        other = rng.choice([t for t in topic_vocab if t != topic])
        words = np.concatenate([words[:4], rng.choice(topic_vocab[other], size=2, replace=False)])
    text = " ".join(words.tolist() + [topic_vocab[topic][rng.integers(0, len(topic_vocab[topic]))]] * 2)
    rows.append({"review_id": i + 1, "review_text": text, "true_topic": topic})
pd.DataFrame(rows).to_csv(OUT / "text_reviews_sample.csv", index=False)

# Market basket sample — long format (transaction_id, item) for Apriori.
items_pool = ["bread", "milk", "eggs", "butter", "diapers", "beer", "coffee", "sugar", "chips", "soda"]
# Build correlated co-purchase patterns: diapers+beer, bread+butter+milk, coffee+sugar
basket_templates = [
    ["bread", "milk", "butter"],
    ["diapers", "beer"],
    ["coffee", "sugar"],
    ["chips", "soda"],
    ["bread", "eggs"],
]
rows = []
n_transactions = 400
for tid in range(1, n_transactions + 1):
    base = basket_templates[rng.integers(0, len(basket_templates))]
    items = set(base)
    n_extra = rng.integers(0, 3)
    extra = rng.choice(items_pool, size=n_extra, replace=False)
    items.update(extra.tolist())
    for it in items:
        rows.append({"transaction_id": tid, "item": it})
pd.DataFrame(rows).to_csv(OUT / "market_basket_sample.csv", index=False)

print("Generated: text_reviews_sample.csv, market_basket_sample.csv")
