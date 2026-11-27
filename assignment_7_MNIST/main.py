import time
from pathlib import Path

import matplotlib.pyplot as plt
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torchvision import datasets, transforms

HERE = Path(__file__).parent

EPOCHS = 5
BATCH_SIZE = 64
LEARNING_RATE = 0.001



def load_mnist():
    transform = transforms.Compose([
        transforms.ToTensor(),                       # pixels 0-255 -> 0-1, shape 1 x 28 x 28
        transforms.Normalize((0.1307,), (0.3081,)),  # mean and std of the MNIST training set
    ])
    train_set = datasets.MNIST(HERE / "data", train=True, download=True, transform=transform)
    test_set = datasets.MNIST(HERE / "data", train=False, download=True, transform=transform)

    train_loader = DataLoader(train_set, batch_size=BATCH_SIZE, shuffle=True)
    test_loader = DataLoader(test_set, batch_size=1000)
    return train_loader, test_loader


class MLP(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            nn.Flatten(),              # 1 x 28 x 28 -> 784
            nn.Linear(784, 128),
            nn.ReLU(),
            nn.Linear(128, 10),        # 10 logits, one per digit
        )

    def forward(self, x):
        return self.net(x)


class CNN(nn.Module):
    """Model B: conv layers + linear head (the small MNIST CNN from the slides)."""
    def __init__(self):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(1, 8, kernel_size=3, padding=1),   # 1 x 28 x 28 -> 8 x 28 x 28
            nn.ReLU(),
            nn.MaxPool2d(2),                             # -> 8 x 14 x 14
            nn.Conv2d(8, 16, kernel_size=3, padding=1),  # -> 16 x 14 x 14
            nn.ReLU(),
            nn.MaxPool2d(2),                             # -> 16 x 7 x 7
        )
        self.head = nn.Sequential(
            nn.Flatten(),                                # -> 784
            nn.Linear(16 * 7 * 7, 10),                   # 10 logits
        )

    def forward(self, x):
        return self.head(self.features(x))


def count_parameters(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


# =============================================================
# 3. TRAINING AND EVALUATION
# =============================================================

def evaluate(model, loader):
    model.eval()                 # evaluation mode
    correct = 0
    with torch.no_grad():        # no gradients needed when only testing
        for images, labels in loader:
            predictions = model(images).argmax(dim=1)
            correct += (predictions == labels).sum().item()
    return correct / len(loader.dataset)


def train(model, train_loader):
    # Same optimizer, learning rate and number of epochs for both models
    optimizer = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE)
    loss_fn = nn.CrossEntropyLoss()

    history = {"loss": [], "train_acc": []}
    start = time.perf_counter()

    for epoch in range(1, EPOCHS + 1):
        model.train()
        total_loss, correct = 0.0, 0

        for images, labels in train_loader:
            optimizer.zero_grad()            # reset gradients from the last step
            logits = model(images)           # forward pass
            loss = loss_fn(logits, labels)   # loss
            loss.backward()                  # backpropagation
            optimizer.step()                 # update the weights

            total_loss += loss.item() * len(labels)
            correct += (logits.argmax(dim=1) == labels).sum().item()

        n = len(train_loader.dataset)
        history["loss"].append(total_loss / n)
        history["train_acc"].append(correct / n)

        print(f"Epoch {epoch}: loss = {history['loss'][-1]:.4f}   "
              f"train acc = {history['train_acc'][-1]:.4f}")

    history["time"] = time.perf_counter() - start
    return history


# =============================================================
# 4. REPORT AND PLOT
# =============================================================

def plot_curves(results):
    epochs = range(1, EPOCHS + 1)
    plt.figure(figsize=(10, 4))

    plt.subplot(1, 2, 1)
    for name, h in results.items():
        plt.plot(epochs, h["loss"], marker="o", label=name)
    plt.title("Training loss")
    plt.xlabel("Epoch")
    plt.ylabel("Cross-entropy loss")
    plt.xticks(epochs)
    plt.grid(True)
    plt.legend()

    plt.subplot(1, 2, 2)
    for name, h in results.items():
        plt.plot(epochs, h["train_acc"], marker="o", label=name)
    plt.title("Training accuracy")
    plt.xlabel("Epoch")
    plt.ylabel("Accuracy")
    plt.xticks(epochs)
    plt.grid(True)
    plt.legend()

    plt.tight_layout()
    plt.savefig(HERE / "training_curves.png")
    plt.show()


def main():
    torch.manual_seed(42)
    train_loader, test_loader = load_mnist()

    models = {"MLP": MLP(), "CNN": CNN()}
    results = {}

    for name, model in models.items():
        print(f"=== Training {name} ({count_parameters(model):,} parameters) ===")
        results[name] = train(model, train_loader)
        results[name]["test_acc"] = evaluate(model, test_loader)  # test set used only once
        print()

    print("=== Results ===")
    print(f"{'Model':<6}{'Test accuracy':>15}{'Parameters':>13}{'Training time':>16}")
    for name, model in models.items():
        h = results[name]
        print(f"{name:<6}{h['test_acc']:>15.4f}{count_parameters(model):>13,}{h['time']:>14.1f} s")

    plot_curves(results)


if __name__ == "__main__":
    main()
