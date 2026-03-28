import torch
import torch.nn as nn
import torch.optim as optim
from torchvision import datasets, transforms
from torch.utils.data import DataLoader
import matplotlib.pyplot as plt
from tqdm import tqdm

from model import MLP


def check_mnist_exists(root):
    import os

    required_files = [
        "train-images-idx3-ubyte.gz",
        "train-labels-idx1-ubyte.gz",
        "t10k-images-idx3-ubyte.gz",
        "t10k-labels-idx1-ubyte.gz",
    ]
    raw_path = os.path.join(root, "MNIST", "raw")
    for f in required_files:
        if not os.path.exists(os.path.join(raw_path, f)):
            return False
    return True


def download_mnist(root):
    print(f"Checking MNIST dataset in {root}...")
    if check_mnist_exists(root):
        print("Dataset already exists!")
        return None, None

    print(f"Downloading MNIST dataset to {root}...")
    train_dataset = datasets.MNIST(root=root, train=True, download=True)
    test_dataset = datasets.MNIST(root=root, train=False, download=True)
    print("Dataset ready!")
    return train_dataset, test_dataset


def train(model, device, train_loader, criterion, optimizer, epoch):
    model.train()
    running_loss = 0.0
    correct = 0
    total = 0

    pbar = tqdm(train_loader, desc=f"Epoch {epoch} [Train]")
    for batch_idx, (data, target) in enumerate(pbar):
        data, target = data.to(device), target.to(device)

        optimizer.zero_grad()
        output = model(data)
        loss = criterion(output, target)
        loss.backward()
        optimizer.step()

        running_loss += loss.item()
        pred = output.argmax(dim=1)
        correct += (pred == target).sum().item()
        total += target.size(0)

        pbar.set_postfix(
            {
                "loss": f"{running_loss / (batch_idx + 1):.4f}",
                "acc": f"{100.0 * correct / total:.2f}%",
            }
        )

    avg_loss = running_loss / len(train_loader)
    accuracy = 100.0 * correct / total
    return avg_loss, accuracy


def validate(model, device, val_loader, criterion):
    model.eval()
    running_loss = 0.0
    correct = 0
    total = 0

    with torch.no_grad():
        pbar = tqdm(val_loader, desc="Validating")
        for batch_idx, (data, target) in enumerate(pbar):
            data, target = data.to(device), target.to(device)
            output = model(data)
            loss = criterion(output, target)

            running_loss += loss.item()
            pred = output.argmax(dim=1)
            correct += (pred == target).sum().item()
            total += target.size(0)

    avg_loss = running_loss / len(val_loader)
    accuracy = 100.0 * correct / total
    return avg_loss, accuracy


def plot_results(train_losses, val_losses, train_accs, val_accs):
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))

    ax1.plot(range(len(train_losses)), train_losses, "b-", label="Train Loss")
    ax1.plot(range(len(val_losses)), val_losses, "r--", label="Val Loss")
    ax1.set_xlabel("Epoch")
    ax1.set_ylabel("Loss")
    ax1.set_title("Training and Validation Loss")
    ax1.legend()
    ax1.grid(True)

    ax2.plot(range(len(train_accs)), train_accs, "b-", label="Train Accuracy")
    ax2.plot(range(len(val_accs)), val_accs, "r--", label="Val Accuracy")
    ax2.set_xlabel("Epoch")
    ax2.set_ylabel("Accuracy (%)")
    ax2.set_title("Training and Validation Accuracy")
    ax2.legend()
    ax2.grid(True)

    plt.tight_layout()
    plt.savefig("out/training_results.png")
    print("Results saved to out/training_results.png")


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    transform = transforms.Compose(
        [transforms.ToTensor(), transforms.Normalize((0.1307,), (0.3081,))]
    )

    print("Loading MNIST dataset...")
    _ = download_mnist("mnist_data")
    train_dataset = datasets.MNIST(
        "mnist_data", train=True, download=False, transform=transform
    )
    test_dataset = datasets.MNIST(
        "mnist_data", train=False, download=False, transform=transform
    )

    val_size = 5000
    train_size = len(train_dataset) - val_size
    train_subset, val_subset = torch.utils.data.random_split(
        train_dataset, [train_size, val_size]
    )

    train_loader = DataLoader(train_subset, batch_size=64, shuffle=True)
    val_loader = DataLoader(val_subset, batch_size=1000, shuffle=False)
    test_loader = DataLoader(test_dataset, batch_size=1000, shuffle=False)

    model = MLP().to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.SGD(model.parameters(), lr=0.01, momentum=0.9)

    num_epochs = 10
    train_losses, val_losses = [], []
    train_accs, val_accs = [], []

    for epoch in range(1, num_epochs + 1):
        train_loss, train_acc = train(
            model, device, train_loader, criterion, optimizer, epoch
        )
        val_loss, val_acc = validate(model, device, val_loader, criterion)

        train_losses.append(train_loss)
        val_losses.append(val_loss)
        train_accs.append(train_acc)
        val_accs.append(val_acc)

        print(
            f"Epoch {epoch}/{num_epochs}: "
            f"Train Loss: {train_loss:.4f}, Train Acc: {train_acc:.2f}% | "
            f"Val Loss: {val_loss:.4f}, Val Acc: {val_acc:.2f}%"
        )

    plot_results(train_losses, val_losses, train_accs, val_accs)

    test_loss, test_acc = validate(model, device, test_loader, criterion)
    print(f"\nTest Accuracy: {test_acc:.2f}%")

    torch.save(model.state_dict(), "out/model.pt")
    print("Model saved to out/model.pt")


if __name__ == "__main__":
    main()
