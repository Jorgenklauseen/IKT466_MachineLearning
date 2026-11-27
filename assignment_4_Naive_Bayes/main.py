import re
import math
import statistics
from collections import Counter

from sklearn.datasets import fetch_20newsgroups

import random

def split_data(texts, labels, val_size=0.2, seed=42):
    """Stratified split: every class gets the same train/val ratio."""
    rng = random.Random(seed)
    train_idx, val_idx = [], []
    for c in sorted(set(labels)):
        idx = [i for i in range(len(texts)) if labels[i] == c]
        rng.shuffle(idx)
        split = int(len(idx) * (1 - val_size))
        train_idx += idx[:split]
        val_idx += idx[split:]

    X_train = [texts[i] for i in train_idx]
    X_val   = [texts[i] for i in val_idx]
    y_train = [labels[i] for i in train_idx]
    y_val   = [labels[i] for i in val_idx]
    return X_train, X_val, y_train, y_val

def train_nb(documents, labels, alpha=1.0):
    """documents: list of tokenized documents (list[list[str]])"""
    classes = sorted(set(labels))
    class_doc_counts = Counter(labels)
    log_priors = {c: math.log(class_doc_counts[c] / len(documents)) for c in classes}

    word_counts = {c: Counter() for c in classes}
    vocab = set()
    for tokens, label in zip(documents, labels):
        word_counts[label].update(tokens)
        vocab.update(tokens)

    class_total_words = {c: sum(word_counts[c].values()) for c in classes}
    # Denominator of the smoothed likelihood is the same for every word, so compute it once per class
    log_denoms = {c: math.log(class_total_words[c] + alpha * len(vocab)) for c in classes}

    return {
        "classes": classes,
        "log_priors": log_priors,
        "word_counts": word_counts,
        "class_total_words": class_total_words,
        "log_denoms": log_denoms,
        "vocab": vocab,
        "alpha": alpha,
    }


def predict_one(model, tokens):
    scores = {}
    for c in model["classes"]:
        score = model["log_priors"][c]
        for word in tokens:
            if word in model["vocab"]:
                count = model["word_counts"][c][word]
                score += math.log(count + model["alpha"]) - model["log_denoms"][c]
        scores[c] = score
    return max(scores, key=scores.get)


def predict_nb(model, documents):
    return [predict_one(model, tokens) for tokens in documents]


STOPWORDS = set("""
a about above after again against all am an and any are aren't as at be
because been before being below between both but by can't cannot could
couldn't did didn't do does doesn't doing don't down during each few for
from further had hadn't has hasn't have haven't having he he'd he'll he's
her here here's hers herself him himself his how how's i i'd i'll i'm i've
if in into is isn't it it's its itself let's me more most mustn't my
myself no nor not of off on once only or other ought our ours ourselves
out over own same shan't she she'd she'll she's should shouldn't so some
such than that that's the their theirs them themselves then there there's
these they they'd they'll they're they've this those through to too under
until up very was wasn't we we'd we'll we're we've were weren't what
what's when when's where where's which while who who's whom why why's
with won't would wouldn't you you'd you'll you're you've your yours
yourself yourselves
""".replace("'", "").split())


def tokenize_raw(text):
    """Minimal tokenization: just split on whitespace."""
    return text.split()

def tokenize_clean(text):
    """Lowercase, strip punctuation/numbers, remove stopwords."""
    text = text.lower().replace("'", "")
    text = re.sub(r"[^a-z\s]", " ", text)  # remove punctuation and digits
    tokens = [t for t in text.split() if t not in STOPWORDS and len(t) > 1]
    return tokens

def evaluate(y_true, y_pred):
    """Accuracy and macro-averaged precision/recall/F1 (unweighted mean over classes)."""
    correct = sum(1 for t, p in zip(y_true, y_pred) if t == p)
    acc = correct / len(y_true)

    precisions, recalls, f1s = [], [], []
    for c in sorted(set(y_true) | set(y_pred)):
        TP = sum(1 for t, p in zip(y_true, y_pred) if t == c and p == c)
        FP = sum(1 for t, p in zip(y_true, y_pred) if t != c and p == c)
        FN = sum(1 for t, p in zip(y_true, y_pred) if t == c and p != c)

        precision = TP / (TP + FP) if (TP + FP) > 0 else 0.0
        recall = TP / (TP + FN) if (TP + FN) > 0 else 0.0
        f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0.0

        precisions.append(precision)
        recalls.append(recall)
        f1s.append(f1)

    return {"accuracy": acc, "precision": statistics.mean(precisions),
            "recall": statistics.mean(recalls), "f1": statistics.mean(f1s)}


def load_data(categories):
    train_raw = fetch_20newsgroups(
        subset="train", categories=categories,
        remove=("headers", "footers", "quotes"),
    )
    test_raw = fetch_20newsgroups(
        subset="test", categories=categories,
        remove=("headers", "footers", "quotes"),
    )
    return train_raw.data, train_raw.target, test_raw.data, test_raw.target, train_raw.target_names


def run_validation_experiment(train_texts, train_labels, tokenizer, val_size, seed, alpha=1.0):
    X_train, X_val, y_train, y_val = split_data(train_texts, train_labels, val_size=val_size, seed=seed)

    X_train_tok = [tokenizer(doc) for doc in X_train]
    X_val_tok = [tokenizer(doc) for doc in X_val]

    model = train_nb(X_train_tok, y_train, alpha=alpha)
    y_pred = predict_nb(model, X_val_tok)

    return evaluate(y_val, y_pred)


SEEDS = (1,2, 42)


def accuracies_over_seeds(texts, labels, tokenizer, val_size, seeds=SEEDS, alpha=1.0):
    return [run_validation_experiment(texts, labels, tokenizer, val_size, s, alpha)["accuracy"]
            for s in seeds]


def summarize(accs):
    # statistics.stdev is the sample standard deviation (divides by n - 1)
    return (f"mean={statistics.mean(accs):.4f}  std={statistics.stdev(accs):.4f}  "
            f"min={min(accs):.4f}  max={max(accs):.4f}")

def top_words(model, c, n=10, min_count=10):
    """Words most typical for class c compared to the strongest other class."""
    others = [o for o in model["classes"] if o != c]

    def log_p(cls, w):
        return math.log(model["word_counts"][cls][w] + model["alpha"]) - model["log_denoms"][cls]

    candidates = [w for w, k in model["word_counts"][c].items() if k >= min_count]
    return sorted(candidates, key=lambda w: log_p(c, w) - max(log_p(o, w) for o in others),
                  reverse=True)[:n]


def sanity_check():
    """Tiny weather example from the lecture: Sunny should give 'No'."""
    docs = [["Sunny"], ["Sunny"], ["Overcast"], ["Rainy"], ["Sunny"]]
    labels = ["No", "Yes", "Yes", "Yes", "No"]
    model = train_nb(docs, labels, alpha=1.0)
    assert predict_one(model, ["Sunny"]) == "No"
    assert predict_one(model, ["Overcast"]) == "Yes"
    print("Sanity check (lecture weather example): OK\n")

CATEGORY_SETS = [
    ["sci.space", "rec.sport.hockey"],
    ["sci.space", "rec.sport.hockey", "comp.graphics", "talk.politics.mideast"],
    None,  # None = all 20 newsgroups
]


def run(categories):
    tokenizers = [("raw", tokenize_raw), ("cleaned", tokenize_clean)]

    print(f"Loading data for categories: {categories or 'all'}")
    train_texts, train_labels, test_texts, test_labels, target_names = load_data(categories)
    print(f"Train: {len(train_texts)}  |  Test: {len(test_texts)}  |  classes: {len(target_names)}\n")

    print("=== Raw vs cleaned text (validation, val_size=0.2, seeds 1, 2, 42) ===")
    for name, tok in tokenizers:
        accs = accuracies_over_seeds(train_texts, train_labels, tok, val_size=0.2)
        print(f"{name:8s} -> {summarize(accs)}")

    print("\n=== Sensitivity to validation split size (cleaned text, seeds 1, 2, 42) ===")
    accs = accuracies_over_seeds(train_texts, train_labels, tokenize_clean, val_size=0.2)
    for seed, acc in zip(SEEDS, accs):
        print(f"seed={seed} -> accuracy={acc:.4f}")
    print(summarize(accs))

    print("\n=== Sensitivity to train/val split seed (cleaned text, val_size=0.2) ===")
    for val_size in [0.1, 0.2, 0.3, 0.5]:
        accs = accuracies_over_seeds(train_texts, train_labels, tokenize_clean, val_size=val_size)
        print(f"val_size={val_size} -> {summarize(accs)}")

    print("\n=== Laplace smoothing alpha (validation, val_size=0.2, seeds 1, 2, 42) ===")
    best_alpha = {}
    for name, tok in tokenizers:
        alpha_means = {}
        for alpha in [0.01, 0.1, 0.5, 1.0, 2.0]:
            accs = accuracies_over_seeds(train_texts, train_labels, tok, val_size=0.2, alpha=alpha)
            alpha_means[alpha] = statistics.mean(accs)
            print(f"{name:8s} alpha={alpha:<4} -> {summarize(accs)}")
        best_alpha[name] = max(alpha_means, key=alpha_means.get)
        print(f"{name:8s} best alpha: {best_alpha[name]}\n")

    
    print("=== Final evaluation on held-out official test set (best alpha per variant) ===")
    for name, tok in tokenizers:
        X_train_tok = [tok(doc) for doc in train_texts]
        X_test_tok = [tok(doc) for doc in test_texts]
        final_model = train_nb(X_train_tok, train_labels, alpha=best_alpha[name])
        y_pred = predict_nb(final_model, X_test_tok)
        result = evaluate(test_labels, y_pred)
        print(f"{name:8s} alpha={best_alpha[name]} -> "
              + ", ".join(f"{k}={v:.4f}" for k, v in result.items()))

        print(f"  Most distinctive words ({name}):")
        for c in final_model["classes"]:
            print(f"    {target_names[c]:26s} {', '.join(top_words(final_model, c, n=8))}")
        print()


def main():
    sanity_check()
    for categories in CATEGORY_SETS:
        run(categories)


if __name__ == "__main__":
    main()