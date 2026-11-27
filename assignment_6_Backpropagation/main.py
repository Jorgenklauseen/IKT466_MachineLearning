import numpy as np
import pandas as pd
from pathlib import Path

HERE = Path(__file__).parent

FEATURES = ["MCG", "GVH", "LIP", "CHG", "AAC", "ALM1", "ALM2"]




def load_data(path):
    df = pd.read_csv(path)
    df = df[df["SITE"].isin(["cp", "im"])]

    X = df[FEATURES].to_numpy(dtype=float)
    y = (df["SITE"] == "im").astype(int).to_numpy()  # cp = 0, im = 1
    return X, y


def zscore(X_train, X_test):
    # Mean and std from the TRAINING set only
    mean = X_train.mean(axis=0)
    std = X_train.std(axis=0)
    std[std == 0] = 1 
    return (X_train - mean) / std, (X_test - mean) / std


def train_test_split(X, y, test_size=0.2, seed=42):
    # Shuffle first: the file has all cp rows first and all im rows last
    rng = np.random.default_rng(seed)
    idx = rng.permutation(len(X))
    n_test = int(len(X) * test_size)
    test, train = idx[:n_test], idx[n_test:]
    return X[train], X[test], y[train], y[test]


def sigmoid(z):
    z = np.clip(z, -500, 500)
    return 1 / (1 + np.exp(-z))

def relu(z):
    return np.maximum(0, z)


# Derivatives of the activations, needed in the backward pass
def sigmoid_derivative(z):
    s = sigmoid(z)
    return s * (1 - s)

def relu_derivative(z):
    return (z > 0).astype(float)  # 1 if z > 0, else 0

DERIVATIVE = {sigmoid: sigmoid_derivative, relu: relu_derivative}


def forward(x, params, hidden_activation):
    """Input -> hidden layer -> output. Returns the values backprop needs."""
    z1 = params["W1"] @ x + params["b1"]      # hidden layer: weighted sum + bias
    a1 = hidden_activation(z1)                # hidden layer: activation
    z2 = params["w2"] @ a1 + params["b2"]     # output neuron: weighted sum + bias
    y_hat = sigmoid(z2)                       # P(im)
    return z1, a1, y_hat



def bce_loss(y_hat, y):
    """Binary cross-entropy: L = -[y*log(y_hat) + (1-y)*log(1-y_hat)]"""
    y_hat = np.clip(y_hat, 1e-12, 1 - 1e-12)  # log(0) = -inf
    return -(y * np.log(y_hat) + (1 - y) * np.log(1 - y_hat))


def test_loss():
    print("--- Test: BCE loss ---")
    print(f"y = 1, y_hat = 0.9 (correct): L = {bce_loss(0.9, 1):.4f}")
    print(f"y = 1, y_hat = 0.1 (wrong):   L = {bce_loss(0.1, 1):.4f}")
    print(f"y = 0, y_hat = 0.1 (correct): L = {bce_loss(0.1, 0):.4f}")
    print(f"y = 0, y_hat = 0.9 (wrong):   L = {bce_loss(0.9, 0):.4f}")
    print()


def backward(x, y, z1, a1, y_hat, params, hidden_activation):
    """Gradients of the loss with respect to every weight and bias (chain rule)."""
    # Output layer
    # dL/dz2 = dL/dy_hat * dy_hat/dz2
    #        = (y_hat - y) / (y_hat(1 - y_hat)) * y_hat(1 - y_hat)
    #        = y_hat - y
    dz2 = y_hat - y
    dw2 = dz2 * a1    # dz2/dw2 = a1
    db2 = dz2         # dz2/db2 = 1

    # Hidden layer: send the error backwards through w2 and the activation
    da1 = dz2 * params["w2"]                       # dz2/da1 = w2
    dz1 = da1 * DERIVATIVE[hidden_activation](z1)  # da1/dz1 = f'(z1)
    dW1 = np.outer(dz1, x)                         # dz1/dW1 = x
    db1 = dz1                                      # dz1/db1 = 1

    return {"W1": dW1, "b1": db1, "w2": dw2, "b2": db2}


def sgd_step(params, grads, lr):
    """Gradient descent: theta <- theta - lr * dL/dtheta"""
    for key in params:
        params[key] -= lr * grads[key]




def train(X, y, hidden_activation, n_hidden=4, epochs=1000, lr=0.01):
    np.random.seed(42)
    n_inputs = X.shape[1]

    params = {
        "W1": np.random.randn(n_hidden, n_inputs) * 0.5,
        "b1": np.zeros(n_hidden),
        "w2": np.random.randn(n_hidden) * 0.5,
        "b2": 0.0,
    }

    for epoch in range(1, epochs + 1):
        total_loss = 0
        for i in np.random.permutation(len(X)):
            z1, a1, y_hat = forward(X[i], params, hidden_activation)
            total_loss += bce_loss(y_hat, y[i])
            grads = backward(X[i], y[i], z1, a1, y_hat, params, hidden_activation)
            sgd_step(params, grads, lr)

        if epoch == 1 or epoch % 100 == 0:
            print(f"Epoch {epoch:4d}: loss = {total_loss / len(X):.4f}")

    return params



def evaluate(name, X, y, params, hidden_activation, n_examples=0):
    p = np.array([forward(x, params, hidden_activation)[2] for x in X])
    pred = (p >= 0.5).astype(int)

    correct = np.sum(pred == y)
    print(f"{name} accuracy: {correct / len(y):.3f} ({correct}/{len(y)} correct)")

    names = ["cp", "im"]
    for i in range(n_examples):
        print(f"  P(im) = {p[i]:.3f}   predicted = {names[pred[i]]}   true = {names[y[i]]}")


def main():
    X, y = load_data(HERE / "ecoli.csv")
    X_train, X_test, y_train, y_test = train_test_split(X, y)
    X_train, X_test = zscore(X_train, X_test)
    print(f"Train: {len(y_train)} rows, test: {len(y_test)} rows")
    print()

    test_loss()

    for hidden_activation in [relu, sigmoid]:
        print(f"=== Training with hidden activation: {hidden_activation.__name__} ===")
        params = train(X_train, y_train, hidden_activation)
        evaluate("Train", X_train, y_train, params, hidden_activation)
        evaluate("Test ", X_test, y_test, params, hidden_activation, n_examples=8)
        print()


if __name__ == "__main__":
    main()