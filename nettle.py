"""
nettle: a minimal high-level interface to PyTorch.

Build, train, and evaluate standard neural network architectures,
multilayer perceptrons, convolutional networks, and more, in a handful
of lines, without writing PyTorch training loops directly.

Originally written for the course 'Artificial Intelligence: From
Concepts to Code'.

Design rule: every function fits on one screen and is meant to be read.
Anyone who wants to see the machinery should open this file, because
this file IS the machinery, written plainly.
"""

import random

import torch
from torch import nn
from torch.utils.data import DataLoader, Subset, random_split
import matplotlib.pyplot as plt


# ---------------------------------------------------------------- data

def load_data(name="mnist", n_train=5000, n_test=1000):
    """Load a dataset of images. Options: "mnist", "fashion", or "kmnist".

    Returns a Data object with .train and .test, each an ImageSet, and
    .classes, the list of label names. Index into .train or .test to get
    a single (image, label) pair, e.g. data.train[101]. Uses a subset of
    the full data so that everything runs fast on any laptop.
    """
    from torchvision import datasets, transforms

    to_tensor = transforms.ToTensor()
    if name == "mnist":
        train = datasets.MNIST("data", train=True, download=True, transform=to_tensor)
        test = datasets.MNIST("data", train=False, download=True, transform=to_tensor)
        classes = [str(i) for i in range(10)]
    elif name == "fashion":
        train = datasets.FashionMNIST("data", train=True, download=True, transform=to_tensor)
        test = datasets.FashionMNIST("data", train=False, download=True, transform=to_tensor)
        classes = ["t-shirt", "trouser", "pullover", "dress", "coat",
                   "sandal", "shirt", "sneaker", "bag", "boot"]
    elif name == "kmnist":
        train = datasets.KMNIST("data", train=True, download=True, transform=to_tensor)
        test = datasets.KMNIST("data", train=False, download=True, transform=to_tensor)
        # Romanised Hiragana labels; check against the KMNIST documentation
        # before presenting these to students.
        classes = ["o", "ki", "su", "tsu", "na", "ha", "ma", "ya", "re", "wo"]
    else:
        raise ValueError('name must be "mnist", "fashion", or "kmnist"')

    data = Data()
    data.train = ImageSet(Subset(train, range(n_train)))
    data.test = ImageSet(Subset(test, range(n_test)))
    data.classes = classes
    data.name = name
    return data


class Data:
    """A dataset of images, split into .train and .test. See load_data."""
    pass


class ImageSet:
    """One split (train or test) of an image dataset.

    Supports len(imageset) and indexing: image, label = imageset[i].
    .shape gives (n_images, channels, height, width).
    """

    def __init__(self, dataset):
        self.dataset = dataset
        image, _ = dataset[0]
        self.shape = (len(dataset),) + tuple(image.shape)

    def __len__(self):
        return len(self.dataset)

    def __getitem__(self, i):
        return self.dataset[i]


def show_image(data, i, split="train"):
    """Plot one image by index, with its label as the title.

    split: "train" or "test".
    """
    images = data.train if split == "train" else data.test
    image, label = images[i]
    plt.figure(figsize=(2.5, 2.5))
    plt.imshow(image[0], cmap="gray")
    plt.title(data.classes[label])
    plt.axis("off")
    plt.show()


def show_images(data, n=8, split="train", size=2.2):
    """Plot n randomly selected images in a grid, at most 4 per row.

    split: "train" or "test". size: width and height of each image in inches.
    """
    images = data.train if split == "train" else data.test
    indices = random.sample(range(len(images)), n)
    cols = min(n, 4)
    rows = (n + cols - 1) // cols

    fig, axes = plt.subplots(rows, cols, figsize=(size * cols, size * rows))
    axes = [axes] if n == 1 else axes.flatten()
    for ax, i in zip(axes, indices):
        image, label = images[i]
        ax.imshow(image[0], cmap="gray")
        ax.set_title(data.classes[label], fontsize=9)
        ax.axis("off")
    for ax in axes[n:]:
        ax.axis("off")
    plt.tight_layout()
    plt.show()


def split_validation(data, fraction=0.2):
    """Hold out a random fraction of data.train as a new data.val.

    The model is never trained on the images used for validation, so
    watching train and validation curves diverge is a genuine check for
    overfitting rather than a foregone conclusion.
    """
    n_val = int(len(data.train) * fraction)
    n_train = len(data.train) - n_val
    train_part, val_part = random_split(data.train.dataset, [n_train, n_val])
    data.train = ImageSet(train_part)
    data.val = ImageSet(val_part)
    return data


# -------------------------------------------------------------- models

def build_mlp(input=28 * 28, hidden=128, output=10, dropout=0.0, batch_norm=False):
    """Build a multilayer perceptron.

    input: number of input features, or a shape tuple like (1, 28, 28) to flatten.
    hidden: size of the hidden layer, or a tuple like (256, 128) for several.
    output: number of output units.
    dropout: dropout probability after each hidden layer (0 = none).
    batch_norm: normalise each hidden layer's outputs before the activation.
    """
    if isinstance(input, tuple):
        in_features = 1
        for d in input:
            in_features *= d
    else:
        in_features = input

    sizes = (hidden,) if isinstance(hidden, int) else tuple(hidden)

    layers = [nn.Flatten()]
    for size in sizes:
        layers.append(nn.Linear(in_features, size))
        if batch_norm:
            layers.append(nn.BatchNorm1d(size))
        layers.append(nn.ReLU())
        if dropout:
            layers.append(nn.Dropout(dropout))
        in_features = size
    layers.append(nn.Linear(in_features, output))

    return nn.Sequential(*layers)


def build_cnn(input=(1, 28, 28), filters=16, hidden=64, output=10, dropout=0.0, batch_norm=False):
    """Build a convolutional network: convolutional layers, then one fully connected hidden layer.

    input: image shape as (channels, height, width).
    filters: number of feature detectors in the first convolutional layer, or a
    tuple like (16, 32) for several. Each convolutional layer is followed by a
    2x2 max pool, which halves height and width.
    hidden: size of the fully connected hidden layer, as a single number.
    output: number of output units.
    dropout: dropout probability after the hidden layer (0 = none).
    batch_norm: normalise each convolutional layer's outputs before the activation.
    """
    filter_counts = (filters,) if isinstance(filters, int) else tuple(filters)

    conv_layers = []
    in_channels = input[0]
    for n in filter_counts:
        conv_layers.append(nn.Conv2d(in_channels, n, kernel_size=3, padding=1))
        if batch_norm:
            conv_layers.append(nn.BatchNorm2d(n))
        conv_layers.append(nn.ReLU())
        conv_layers.append(nn.MaxPool2d(2))
        in_channels = n
    conv_layers.append(nn.Flatten())
    conv_stack = nn.Sequential(*conv_layers)

    with torch.no_grad():
        flat_size = conv_stack(torch.zeros(1, *input)).shape[1]

    classifier = [nn.Linear(flat_size, hidden), nn.ReLU()]
    if dropout:
        classifier.append(nn.Dropout(dropout))
    classifier.append(nn.Linear(hidden, output))

    return nn.Sequential(conv_stack, *classifier)


# ------------------------------------------------------------ training

def train(model, data, epochs=3, learning_rate=0.001, batch_size=64):
    """Train a model on a dataset. Prints progress, returns the history.

    Try changing epochs and learning_rate and watch what happens to
    the loss and the accuracy.
    """
    loader = DataLoader(data.train, batch_size=batch_size, shuffle=True)
    loss_fn = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate)
    history = {"loss": [], "accuracy": []}

    for epoch in range(1, epochs + 1):
        model.train()
        total_loss = 0.0
        for images, labels in loader:
            optimizer.zero_grad()
            loss = loss_fn(model(images), labels)
            loss.backward()
            optimizer.step()
            total_loss += loss.item() * len(labels)
        avg_loss = total_loss / len(data.train)
        acc = accuracy(model, data)
        history["loss"].append(avg_loss)
        history["accuracy"].append(acc)
        print(f"epoch {epoch}: loss = {avg_loss:.3f}, test accuracy = {acc:.1%}")

    return history


def accuracy(model, data, batch_size=256):
    """The proportion of test images the model classifies correctly."""
    return evaluate(model, data.test, batch_size=batch_size)[1]


def evaluate(model, images, batch_size=256):
    """Cross-entropy loss and accuracy of a model over one ImageSet.

    images is data.train, data.val, or data.test, not the whole Data object,
    since loss and accuracy make sense for any split, not just the test set.
    Returns (loss, accuracy).
    """
    loss_fn = nn.CrossEntropyLoss()
    loader = DataLoader(images, batch_size=batch_size)
    model.eval()
    total_loss, correct, total = 0.0, 0, 0
    with torch.no_grad():
        for batch_images, labels in loader:
            logits = model(batch_images)
            total_loss += loss_fn(logits, labels).item() * len(labels)
            correct += (logits.argmax(dim=1) == labels).sum().item()
            total += len(labels)
    return total_loss / total, correct / total


def plot_history(history):
    """Plot the training loss and test accuracy over epochs."""
    fig, axes = plt.subplots(1, 2, figsize=(9, 3))
    axes[0].plot(history["loss"], marker="o")
    axes[0].set(xlabel="epoch", ylabel="loss", title="Training loss")
    axes[1].plot(history["accuracy"], marker="o")
    axes[1].set(xlabel="epoch", ylabel="accuracy", title="Test accuracy")
    plt.tight_layout()
    plt.show()


def show_mistakes(model, data, n=8):
    """Display n test images that the model got wrong."""
    loader = DataLoader(data.test, batch_size=256)
    model.eval()
    shown = 0
    fig, axes = plt.subplots(1, n, figsize=(1.4 * n, 1.8))
    with torch.no_grad():
        for images, labels in loader:
            predictions = model(images).argmax(dim=1)
            for i in range(len(labels)):
                if predictions[i] != labels[i] and shown < n:
                    ax = axes[shown]
                    ax.imshow(images[i, 0], cmap="gray")
                    ax.set_title(
                        f"said {data.classes[predictions[i]]}\nwas {data.classes[labels[i]]}",
                        fontsize=8,
                    )
                    ax.axis("off")
                    shown += 1
            if shown >= n:
                break
    plt.show()


# ----------------------------------------------------- experimentation

class Trainer:
    """A model plus its optimizer and training history.

    Unlike train(), a Trainer keeps its state between calls, so repeated
    calls to .fit() continue training rather than starting over, which is
    what makes "train 10 more epochs and see if it's still improving" a
    single extra line rather than a full rerun. Call .reset() to
    reinitialise the model's weights and start again from scratch.

        model = build_mlp(hidden=128)
        trainer = Trainer(model, optimizer="adam", learning_rate=0.001)
        trainer.fit(data, epochs=10)   # epochs 1-10
        trainer.fit(data, epochs=10)   # epochs 11-20, continuing
        trainer.reset()                # fresh weights, back to epoch 0

    If data has a .val split (see split_validation), validation loss and
    accuracy are tracked alongside training loss and accuracy.
    """

    optimizers = {"adam": torch.optim.Adam, "sgd": torch.optim.SGD}

    def __init__(self, model, optimizer="adam", learning_rate=0.001, weight_decay=0.0):
        self.model = model
        self.optimizer_name = optimizer
        self.learning_rate = learning_rate
        self.weight_decay = weight_decay
        self._new_optimizer()
        self.epoch = 0
        self.history = {"train_loss": [], "train_accuracy": [], "val_loss": [], "val_accuracy": []}

    def _new_optimizer(self):
        if self.optimizer_name not in self.optimizers:
            raise ValueError(f"optimizer must be one of {list(self.optimizers)}")
        optimizer_cls = self.optimizers[self.optimizer_name]
        self.optimizer = optimizer_cls(
            self.model.parameters(), lr=self.learning_rate, weight_decay=self.weight_decay
        )

    def reset(self):
        """Reinitialise every layer's weights and start training from scratch."""
        for module in self.model.modules():
            if hasattr(module, "reset_parameters"):
                module.reset_parameters()
        self._new_optimizer()
        self.epoch = 0
        self.history = {"train_loss": [], "train_accuracy": [], "val_loss": [], "val_accuracy": []}

    def fit(self, data, epochs=10, batch_size=64, report="loss+accuracy"):
        """Train for `epochs` more epochs, continuing from the current state.

        report: "loss+accuracy" (default), "loss", or None/False to train silently.
        """
        loss_fn = nn.CrossEntropyLoss()
        loader = DataLoader(data.train, batch_size=batch_size, shuffle=True)

        for _ in range(epochs):
            self.epoch += 1
            self.model.train()
            total_loss, correct = 0.0, 0
            for images, labels in loader:
                self.optimizer.zero_grad()
                logits = self.model(images)
                loss = loss_fn(logits, labels)
                loss.backward()
                self.optimizer.step()
                total_loss += loss.item() * len(labels)
                correct += (logits.argmax(dim=1) == labels).sum().item()

            train_loss = total_loss / len(data.train)
            train_acc = correct / len(data.train)
            self.history["train_loss"].append(train_loss)
            self.history["train_accuracy"].append(train_acc)

            show_accuracy = report and "accuracy" in report
            parts = [f"epoch {self.epoch}: train loss = {train_loss:.3f}"]
            if show_accuracy:
                parts.append(f"train accuracy = {train_acc:.1%}")

            if hasattr(data, "val"):
                val_loss, val_acc = evaluate(self.model, data.val)
                self.history["val_loss"].append(val_loss)
                self.history["val_accuracy"].append(val_acc)
                parts.append(f"val loss = {val_loss:.3f}")
                if show_accuracy:
                    parts.append(f"val accuracy = {val_acc:.1%}")

            if report:
                print(", ".join(parts))

    def plot_loss(self):
        """Plot training loss, and validation loss if there is any, per epoch."""
        plt.figure()
        plt.plot(self.history["train_loss"], marker="o", label="train")
        if self.history["val_loss"]:
            plt.plot(self.history["val_loss"], marker="o", label="validation")
        plt.xlabel("epoch")
        plt.ylabel("cross-entropy loss")
        plt.title("Loss")
        plt.legend()
        plt.show()

    def plot_accuracy(self):
        """Plot training accuracy, and validation accuracy if there is any, per epoch."""
        plt.figure()
        plt.plot(self.history["train_accuracy"], marker="o", label="train")
        if self.history["val_accuracy"]:
            plt.plot(self.history["val_accuracy"], marker="o", label="validation")
        plt.xlabel("epoch")
        plt.ylabel("accuracy")
        plt.title("Accuracy")
        plt.legend()
        plt.show()


def confusion_matrix(model, data, split="test", batch_size=256, normalize=False):
    """Count predicted vs. true labels. Rows are the true class, columns the prediction.

    normalize: if True, each row sums to 1, giving the proportion of each
    true class predicted as each class, rather than raw counts.
    """
    images = getattr(data, split)
    loader = DataLoader(images, batch_size=batch_size)
    n = len(data.classes)
    matrix = torch.zeros(n, n, dtype=torch.int64)
    model.eval()
    with torch.no_grad():
        for batch_images, labels in loader:
            predictions = model(batch_images).argmax(dim=1)
            for true, pred in zip(labels, predictions):
                matrix[true, pred] += 1
    if normalize:
        matrix = matrix / matrix.sum(dim=1, keepdim=True)
    return matrix


def plot_confusion_matrix(model, data, split="test", batch_size=256, normalize=False):
    """Plot a confusion matrix as a heatmap, with values annotated in each cell.

    normalize: if True, show each row as a percentage of that true class,
    rather than raw counts.
    """
    matrix = confusion_matrix(model, data, split=split, batch_size=batch_size, normalize=normalize)
    n = len(data.classes)
    fig, ax = plt.subplots(figsize=(0.6 * n + 2, 0.6 * n + 2))
    im = ax.imshow(matrix, cmap="Blues", vmin=0, vmax=1 if normalize else None)
    ax.set_xticks(range(n))
    ax.set_xticklabels(data.classes, rotation=45, ha="right")
    ax.set_yticks(range(n))
    ax.set_yticklabels(data.classes)
    ax.set_xlabel("predicted")
    ax.set_ylabel("true")
    threshold = matrix.max() / 2
    for i in range(n):
        for j in range(n):
            value = matrix[i, j]
            label = f"{value:.0%}" if normalize else f"{int(value)}"
            color = "white" if value > threshold else "black"
            ax.text(j, i, label, ha="center", va="center", fontsize=8, color=color)
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    plt.tight_layout()
    plt.show()
