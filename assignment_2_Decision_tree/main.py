from pathlib import Path

import numpy as np
import pandas as pd

FEATURES = ["Pclass", "Sex", "Age", "SibSp", "Parch", "Fare", "Embarked"]
LABELS = np.array(["Not Survived", "Survived"])
SEEDS = [42, 43, 44] 
FOLDER = Path(__file__).parent  



# Shared building blocks

def entropy(counts):
    counts = np.asarray(counts, dtype=float)
    p = counts / counts.sum(axis=-1, keepdims=True)
    return -np.sum(p * np.log2(p, where=p > 0, out=np.zeros_like(p)), axis=-1)


def class_counts(y, w=None):
    return np.bincount(y, weights=w, minlength=2)


class Node:
    def __init__(self, counts):
        self.counts = counts    
        self.feature = None     
        self.threshold = None   
        self.children = {}     
        self.weights = {}       

    @property
    def label(self):
        return int(np.argmax(self.counts))


# Part 1: ID3
class ID3:
    def fit(self, X, y):
        self.root = self._build(X, y, list(X.columns))
        return self

    def _build(self, X, y, features):
        node = Node(class_counts(y))
        if len(np.unique(y)) == 1 or not features:
            return node

        gains = {f: self._information_gain(X[f].to_numpy(), y) for f in features}
        best = max(gains, key=gains.get)
        if gains[best] <= 0:
            return node

        node.feature = best
        remaining = [f for f in features if f != best]
        x = X[best].to_numpy()
        for value in pd.unique(x):
            mask = x == value
            node.children[value] = self._build(X[mask], y[mask], remaining)
        return node

    @staticmethod
    def _information_gain(x, y):
        remainder = sum(np.mean(x == v) * entropy(class_counts(y[x == v])) for v in pd.unique(x))
        return entropy(class_counts(y)) - remainder

    def predict(self, X):
        return np.array([self._predict_row(row) for row in X.to_dict("records")])

    def _predict_row(self, row):
        node = self.root
        while node.feature is not None and row[node.feature] in node.children:
            node = node.children[row[node.feature]]
        return node.label



# Part 3: C4.5
class C45:
    def __init__(self, min_leaf=2):
        self.min_leaf = min_leaf  # at least two branches must hold this many samples

    def fit(self, X, y):
        self.root = self._build(X, y, np.ones(len(y)))
        return self

    def _build(self, X, y, w):
        node = Node(class_counts(y, w))
        if node.counts.max() == node.counts.sum():
            return node

        splits = {f: self._evaluate_split(X[f].to_numpy(), y, w) for f in X.columns}
        splits = {f: s for f, s in splits.items() if s is not None and s[0] > 1e-9}
        if not splits:
            return node

        mean_gain = np.mean([s[0] for s in splits.values()])
        candidates = [f for f in splits if splits[f][0] >= mean_gain - 1e-9]
        best = max(candidates, key=lambda f: splits[f][1])
        node.feature, node.threshold = best, splits[best][2]

        x = X[best].to_numpy()
        known = pd.notna(x)
        for value, mask in self._branches(x, node.threshold).items():
            share = w[mask].sum() / w[known].sum()
            members = mask | ~known  
            node.weights[value] = share
            node.children[value] = self._build(
                X[members], y[members], np.where(mask, w, w * share)[members]
            )
        return node

    @staticmethod
    def _branches(x, threshold):
        if threshold is None:
            return {v: x == v for v in pd.unique(x[pd.notna(x)])}
        return {True: x <= threshold, False: x > threshold}

    def _evaluate_split(self, x, y, w):
        known = pd.notna(x)
        threshold = None
        if x.dtype != object: 
            threshold = self._best_threshold(x[known], y[known], w[known])
            if threshold is None:
                return None

        masks = list(self._branches(x, threshold).values())
        sizes = np.array([w[m].sum() for m in masks])
        if np.sum(sizes >= self.min_leaf) < 2:
            return None

        remainder = sum(s * entropy(class_counts(y[m], w[m])) for s, m in zip(sizes, masks))
        gain = entropy(class_counts(y[known], w[known])) - remainder / sizes.sum()
        gain *= sizes.sum() / w.sum() 
        return gain, gain / entropy(sizes), threshold

    def _best_threshold(self, x, y, w):
        order = np.argsort(x)
        x, y, w = x[order], y[order], w[order]
        left = np.cumsum(np.eye(2)[y] * w[:, None], axis=0)  # class weights left of each cut
        right = class_counts(y, w) - left
        valid = (x[:-1] < x[1:]) \
            & (left.sum(axis=1) >= self.min_leaf)[:-1] & (right.sum(axis=1) >= self.min_leaf)[:-1]
        cuts = np.flatnonzero(valid)
        if len(cuts) == 0:
            return None
        left, right = left[cuts], right[cuts]
        cost = left.sum(axis=1) * entropy(left) + right.sum(axis=1) * entropy(right)
        best = cuts[np.argmin(cost)]
        return (x[best] + x[best + 1]) / 2

    def prune(self, X_val, y_val):
        def errors():
            return np.sum(self.predict(X_val) != y_val)

        def visit(node):
            if node.feature is None:
                return
            for child in node.children.values():
                visit(child)
            before, feature = errors(), node.feature
            node.feature = None          
            if errors() > before:
                node.feature = feature   

        visit(self.root)
        return self

    def predict(self, X):
        rows = X.to_dict("records")
        return np.array([int(np.argmax(self._distribution(self.root, row))) for row in rows])

    def _distribution(self, node, row):
        if node.feature is None:
            return node.counts / node.counts.sum()

        value = row[node.feature]
        key = value if node.threshold is None else value <= node.threshold
        if pd.isna(value) or key not in node.children:
            return sum(share * self._distribution(node.children[k], row)
                       for k, share in node.weights.items())
        return self._distribution(node.children[key], row)



# Part 2 and 4: Random Forest
class RandomForest:
    def __init__(self, make_tree, n_trees=100, n_features=4, seed=SEEDS[0]):
        self.make_tree = make_tree
        self.n_trees = n_trees
        self.n_features = n_features
        self.rng = np.random.default_rng(seed)

    def fit(self, X, y):
        self.trees = []
        for _ in range(self.n_trees):
            rows = self.rng.integers(0, len(y), len(y))  # bootstrap sample
            cols = self.rng.choice(X.columns, self.n_features, replace=False)
            self.trees.append(self.make_tree().fit(X.iloc[rows][cols], y[rows]))
        return self

    def predict(self, X):
        votes = np.array([tree.predict(X) for tree in self.trees])
        return (votes.mean(axis=0) > 0.5).astype(int)


# Data and evaluation
def discretize(X, X_train):
    """Make every feature categorical for ID3: Age and Fare are binned on the
    training quartiles and missing values become their own category."""
    X = X.copy()
    for col in ["Age", "Fare"]:
        edges = X_train[col].quantile([0.25, 0.5, 0.75]).to_numpy()
        X[col] = pd.cut(X[col], [-np.inf, *edges, np.inf], labels=False)
    return X.astype(object).fillna("Missing")


def evaluate(y_true, y_pred):
    tp = np.sum((y_pred == 1) & (y_true == 1))
    fp = np.sum((y_pred == 1) & (y_true == 0))
    fn = np.sum((y_pred == 0) & (y_true == 1))
    precision, recall = tp / (tp + fp), tp / (tp + fn)
    return {
        "Accuracy": np.mean(y_pred == y_true),
        "Precision": precision,
        "Recall": recall,
        "F1": 2 * precision * recall / (precision + recall),
    }


def run(data, seed):
    """Train and evaluate all four models on one random train/test split."""
    X, y = data[FEATURES], data["Survived"].to_numpy()

    # 80/20 train/test split; a quarter of the training data is held out for pruning.
    order = np.random.default_rng(seed).permutation(len(y))
    n_test, n_val = len(y) // 5, len(y) // 5
    test, val, grow = order[:n_test], order[n_test:n_test + n_val], order[n_test + n_val:]
    train = np.concatenate([val, grow])

    X_cat_train, X_cat_test = discretize(X.iloc[train], X.iloc[train]), discretize(X.iloc[test], X.iloc[train])

    predictions = {
        "ID3": ID3().fit(X_cat_train, y[train]).predict(X_cat_test),
        "RF-ID3": RandomForest(ID3, seed=seed).fit(X_cat_train, y[train]).predict(X_cat_test),
        "C4.5": C45().fit(X.iloc[grow], y[grow]).prune(X.iloc[val], y[val]).predict(X.iloc[test]),
        "RF-C4.5": RandomForest(C45, seed=seed).fit(X.iloc[train], y[train]).predict(X.iloc[test]),
    }

    results = pd.DataFrame({name: evaluate(y[test], pred) for name, pred in predictions.items()}).T

    output = pd.DataFrame({"PassengerId": data["PassengerId"].to_numpy()[test], "Actual": LABELS[y[test]]})
    for name, pred in predictions.items():
        output[name] = LABELS[pred]
    return results, output


def main():
    data = pd.read_csv(FOLDER / "titanic.csv")

    all_results = []
    for seed in SEEDS:
        results, output = run(data, seed)
        all_results.append(results)
        print(f"Seed {seed}:")
        print(results.round(3), "\n")
        if seed == SEEDS[0]: 
            output.to_csv(FOLDER / "predictions.csv", index=False)
            print(output.head(10).to_string(index=False), "\n")

    print(f"Mean over {len(SEEDS)} splits:")
    print((sum(all_results) / len(all_results)).round(3))


if __name__ == "__main__":
    main()