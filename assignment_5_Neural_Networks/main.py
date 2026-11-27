import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path

HERE = Path(__file__).parent

FEATURES = ["MCG", "GVH", "LIP", "CHG", "AAC", "ALM1", "ALM2"]

def load_data(path):
    df = pd.read_csv(path)

    df = df[df["SITE"].isin(["cp", "im"])]

    X = df[FEATURES].to_numpy(dtype=float)
    y = (df["SITE"] == "im").astype(int).to_numpy()  # cp = 0, im = 1
    return X, y


def zscore(X):
    mean = X.mean(axis=0)
    std = X.std(axis=0)
    std[std == 0] = 1  # constant feature (CHG) becomes 0 instead of nan
    return (X - mean) / std


def sigmoid(z):
    z = np.clip(z, -500, 500)  
    return 1 / (1 + np.exp(-z))

def relu(z):
    return np.maximum(0, z)



def neuron(x, w, b, activation):
    z = np.dot(w, x) + b
    return activation(z)


def layer(x, W, b, activation):
    outputs = []
    for i in range(len(W)):
        outputs.append(neuron(x, W[i], b[i], activation))
    return np.array(outputs)


def forward(x, W_hidden, b_hidden, W_output, b_output, hidden_activation):
    hidden = layer(x, W_hidden, b_hidden, hidden_activation)
    output = layer(hidden, W_output, b_output, sigmoid)
    return output[0]  # probability of the class im


def check(name, result, expected):
    if abs(result - expected) < 0.0001:
        status = "OK"
    else:
        status = "FAIL"
    print(f"{name}: {result:.4f}  (expected {expected:.4f})  {status}")

def test_fixed_weights():
    # The numbers are chosen so the answer can be calculated by hand.
    print("--- Test: single neuron (example from the slides) ---")
    x_test = np.array([1, 0, 1])
    w_test = np.array([-0.1, 0.2, -0.2])
    # z = (-0.1)(1) + (0.2)(0) + (-0.2)(1) = -0.3
    check("Sigmoid", neuron(x_test, w_test, 0, sigmoid), 0.4256)
    check("ReLU   ", neuron(x_test, w_test, 0, relu), 0.0)
    print()

    print("--- Test: full network with fixed weights ---")
    W_hidden = np.array([[-0.1, 0.2, -0.2],
                         [0.3, 0.1, 0.5]])
    b_hidden = np.array([0.0, 0.1])
    W_output = np.array([[0.5, -1.0]])
    b_output = np.array([0.2])
    # Hidden layer (ReLU):
    #   neuron 1: z = -0.3                  -> relu = 0
    #   neuron 2: z = 0.3 + 0.5 + 0.1 = 0.9 -> relu = 0.9
    # Output (sigmoid):
    #   z = 0.5*0 + (-1.0)*0.9 + 0.2 = -0.7 -> sigmoid(-0.7) = approx. 0.3318
    result = forward(x_test, W_hidden, b_hidden, W_output, b_output, relu)
    check("Network", result, 0.3318)
    print()

def evaluate_all(X, y, W_hidden, b_hidden, W_output, b_output):
    for hidden_activation in [sigmoid, relu]:
        p = np.array([forward(x, W_hidden, b_hidden, W_output, b_output, hidden_activation) for x in X])
        pred = (p >= 0.5).astype(int)
        print("--- All rows, hidden activation:", hidden_activation.__name__, "---")
        print(f"Accuracy: {(pred == y).mean():.3f}")
        print(f"Predicted im: {pred.sum()} of {len(y)}")
        print(f"P(im) range: {p.min():.2f} - {p.max():.2f}")
        print(f"Mean P(im) true cp: {p[y == 0].mean():.3f}   true im: {p[y == 1].mean():.3f}")
        print()

def run_on_data(X, y):
    np.random.seed(42)
    n_inputs = X.shape[1]  # 7 features
    n_hidden = 4           

    W_hidden = np.random.randn(n_hidden, n_inputs) * 0.5
    b_hidden = np.zeros(n_hidden)
    W_output = np.random.randn(1, n_hidden) * 0.5
    b_output = np.zeros(1)

    for hidden_activation in [sigmoid, relu]:
        print("--- Hidden activation:", hidden_activation.__name__, "---")
        for i in [0, 1, 2, 150, 151, 152]:  # rows 0-142 are cp, 143-219 are im
            p = forward(X[i], W_hidden, b_hidden, W_output, b_output, hidden_activation)
            pred = "im" if p >= 0.5 else "cp"
            true = "im" if y[i] == 1 else "cp"
            print(f"Row {i}: P(im) = {p:.3f}   predicted = {pred}   true = {true}")
        print()
        
    evaluate_all(X, y, W_hidden, b_hidden, W_output, b_output)
    


def plot_activations():
    z = np.linspace(-6, 6, 200)

    plt.figure(figsize=(10, 4))

    plt.subplot(1, 2, 1)
    plt.plot(z, sigmoid(z))
    plt.title("Sigmoid")
    plt.xlabel("z")
    plt.ylabel("g(z)")
    plt.grid(True)

    plt.subplot(1, 2, 2)
    plt.plot(z, relu(z))
    plt.title("ReLU")
    plt.xlabel("z")
    plt.ylabel("g(z)")
    plt.grid(True)

    plt.tight_layout()
    plt.savefig(HERE / "activations.png")
    plt.show()


def main():
    X, y = load_data(HERE / "ecoli.csv")
    X = zscore(X)

    print("X shape:", X.shape)
    print("Number of cp (0):", np.sum(y == 0), " Number of im (1):", np.sum(y == 1))
    print("Mean after z-score:", np.round(X.mean(axis=0), 3))
    print("Std after z-score: ", np.round(X.std(axis=0), 3))
    print()

    test_fixed_weights()
    run_on_data(X, y)
    plot_activations()


if __name__ == "__main__":
    main()
