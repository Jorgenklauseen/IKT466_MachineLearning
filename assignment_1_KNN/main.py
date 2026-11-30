from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt

HERE = Path(__file__).parent

def load_data(path, split_ratio=0.8):
    dataset = np.loadtxt(path, delimiter=",")
    np.random.shuffle(dataset)

    split = int(len(dataset) * split_ratio)

    X_train = dataset[:split, 0:8]
    X_val = dataset[split:, 0:8]
    Y_train = dataset[:split, 8]
    Y_val = dataset[split:, 8]

    return X_train, X_val, Y_train, Y_val


# Columns where 0 means the measurement is missing: glucose, blood pressure, skin thickness, insulin, BMI
MISSING_COLUMNS = [1, 2, 3, 4, 5]


# Replace missing values (0) with the median of the TRAINING set
def replace_zeros(X_train, X_val):
    X_train, X_val = X_train.copy(), X_val.copy()
    for col in MISSING_COLUMNS:
        median = np.median(X_train[X_train[:, col] != 0, col])
        X_train[X_train[:, col] == 0, col] = median
        X_val[X_val[:, col] == 0, col] = median
    return X_train, X_val


def standardize(X_train, X_val):
    mean = X_train.mean(axis=0)
    std = X_train.std(axis=0)
    return (X_train - mean) / std, (X_val - mean) / std


# Distance (Euclidean Distance function)
def euclidean_distance(one, two):
    return np.linalg.norm(one - two)


def knn_predict(training_data, training_labels, test_point, k):
    distances = []

    for i in range(len(training_data)):
        distance = euclidean_distance(test_point, training_data[i])
        distances.append((distance, training_labels[i]))

    distances.sort(key=lambda x: x[0])
    k_nearest_labels = [label for _, label in distances[:k]]
    predicted_label = max(set(k_nearest_labels), key=k_nearest_labels.count)

    return predicted_label


def evaluate(X_train, Y_train, X, Y, k):
    TP = TN = FP = FN = 0
    predictions = []

    for i in range(len(X)):
        pred = knn_predict(X_train, Y_train, X[i], k)
        predictions.append(pred)

        if Y[i] == 1 and pred == 1:
            TP += 1
        elif Y[i] == 1 and pred == 0:
            FN += 1
        elif Y[i] == 0 and pred == 1:
            FP += 1
        elif Y[i] == 0 and pred == 0:
            TN += 1

    accuracy = (TP + TN) / (TP + TN + FP + FN)
    recall = TP / (TP + FN) if (TP + FN) > 0 else 0.0
    precision = TP / (TP + FP) if (TP + FP) > 0 else 0.0
    f1_score = 2 * TP / (2 * TP + FP + FN) if (2 * TP + FP + FN) > 0 else 0.0
    mse = np.mean((Y - np.array(predictions)) ** 2)

    return {"accuracy": accuracy, "recall": recall, "precision": precision,
            "f1": f1_score, "mse": mse, "TP": TP, "TN": TN, "FP": FP, "FN": FN}


def print_results(k, results):
    print(f"\nBest k (highest mean validation F1 over 5 folds): {k}")
    print("Results on the test set:")
    print(f"Accuracy:  {results['accuracy']:.2f} ({results['accuracy'] * 100:.2f}%)")
    print(f"Recall:    {results['recall']:.2f} ({results['recall'] * 100:.2f}%)")
    print(f"Precision: {results['precision']:.2f} ({results['precision'] * 100:.2f}%)")
    print(f"F1 Score:  {results['f1']:.2f} ({results['f1'] * 100:.2f}%)")
    print(f"MSE:       {results['mse']:.2f}")

    print("\nConfusion matrix:")
    print("              Pred 0  Pred 1")
    print(f"Actual 0      {results['TN']:6d}  {results['FP']:6d}")
    print(f"Actual 1      {results['FN']:6d}  {results['TP']:6d}")


def plot_results(k_values, train_results, val_results):
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4))

    ax1.plot(k_values, [r["accuracy"] for r in train_results], marker="o", label="Train")
    ax1.plot(k_values, [r["accuracy"] for r in val_results], marker="o", label="Validation")
    ax1.set_title("Accuracy vs K")
    ax1.set_xlabel("K")
    ax1.set_ylabel("Accuracy")
    ax1.grid()
    ax1.legend()

    ax2.plot(k_values, [r["mse"] for r in train_results], marker="o", label="Train")
    ax2.plot(k_values, [r["mse"] for r in val_results], marker="o", label="Validation")
    ax2.set_title("Loss (MSE) vs K")
    ax2.set_xlabel("K")
    ax2.set_ylabel("MSE")
    ax2.grid()
    ax2.legend()

    plt.tight_layout()
    plt.savefig(HERE / "knn_accuracy_loss.png", dpi=150)
    plt.show()


def main():
    np.random.seed(7)

    X_train, X_test, Y_train, Y_test = load_data(HERE / "pima-indians-diabetes.csv")

    k_values = range(1, 32, 2)
    folds = np.array_split(np.arange(len(X_train)), 5)
    fold_train = {k: [] for k in k_values}
    fold_val = {k: [] for k in k_values}

    for val_idx in folds:
        train_idx = np.setdiff1d(np.arange(len(X_train)), val_idx)
  
        X_tr, X_val = replace_zeros(X_train[train_idx], X_train[val_idx])
        X_tr, X_val = standardize(X_tr, X_val)
        Y_tr, Y_val = Y_train[train_idx], Y_train[val_idx]

        for k in k_values:
            fold_train[k].append(evaluate(X_tr, Y_tr, X_tr, Y_tr, k))
            fold_val[k].append(evaluate(X_tr, Y_tr, X_val, Y_val, k))

    metrics = ["accuracy", "recall", "precision", "f1", "mse"]
    train_results = [{m: np.mean([r[m] for r in fold_train[k]]) for m in metrics} for k in k_values]
    val_results = [{m: np.mean([r[m] for r in fold_val[k]]) for m in metrics} for k in k_values]

    for k, train_res, val_res in zip(k_values, train_results, val_results):
        f1_std = np.std([r["f1"] for r in fold_val[k]])
        print(f"k={k:2d}  train acc: {train_res['accuracy']:.3f}  "
              f"val acc: {val_res['accuracy']:.3f}  val precision: {val_res['precision']:.3f}  "
              f"val recall: {val_res['recall']:.3f}  "
              f"val F1: {val_res['f1']:.3f} (+/- {f1_std:.3f})  val MSE: {val_res['mse']:.3f}")

    best_k = k_values[int(np.argmax([r["f1"] for r in val_results]))]

    X_train_s, X_test_s = replace_zeros(X_train, X_test)
    X_train_s, X_test_s = standardize(X_train_s, X_test_s)
    print_results(best_k, evaluate(X_train_s, Y_train, X_test_s, Y_test, best_k))

    plot_results(k_values, train_results, val_results)


if __name__ == "__main__":
    main()