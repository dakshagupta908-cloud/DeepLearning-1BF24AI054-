import argparse
import numpy as np
import matplotlib.pyplot as plt


SEED = 42


def parse_args():
    parser = argparse.ArgumentParser(description="NumPy RNN with BPTT")
    parser.add_argument("--data", type=str, default=None)
    parser.add_argument("--generate-demo", action="store_true")
    parser.add_argument("--sequence-length", type=int, default=20)
    parser.add_argument("--hidden-size", type=int, default=24)
    parser.add_argument("--epochs", type=int, default=300)
    parser.add_argument("--learning-rate", type=float, default=0.03)
    parser.add_argument("--seed", type=int, default=SEED)
    return parser.parse_args()


class NumPyRNN:
    def __init__(self, input_size, hidden_size, output_size, seed=SEED):
        rng = np.random.default_rng(seed)
        scale_x = np.sqrt(1.0 / input_size)
        scale_h = np.sqrt(1.0 / hidden_size)
        scale_y = np.sqrt(1.0 / hidden_size)
        self.params = {
            "Wx": rng.normal(0, scale_x, (input_size, hidden_size)),
            "Wh": rng.normal(0, scale_h, (hidden_size, hidden_size)),
            "bh": np.zeros((1, hidden_size)),
            "Wy": rng.normal(0, scale_y, (hidden_size, output_size)),
            "by": np.zeros((1, output_size)),
        }

    def forward(self, X, cache_hidden=False):
        batch_size, sequence_length, _ = X.shape
        hidden_size = self.params["Wh"].shape[0]
        h = np.zeros((batch_size, hidden_size))
        hidden_states = np.zeros((batch_size, sequence_length + 1, hidden_size))
        hidden_states[:, 0, :] = h
        for t in range(sequence_length):
            h = np.tanh(
                X[:, t, :] @ self.params["Wx"]
                + h @ self.params["Wh"]
                + self.params["bh"]
            )
            hidden_states[:, t + 1, :] = h
        logits = h @ self.params["Wy"] + self.params["by"]
        logits = logits - logits.max(axis=1, keepdims=True)
        probabilities = np.exp(logits)
        probabilities /= probabilities.sum(axis=1, keepdims=True)
        if cache_hidden:
            return probabilities, hidden_states
        return probabilities

    def loss_and_grads(self, X, y):
        batch_size, sequence_length, _ = X.shape
        hidden_size = self.params["Wh"].shape[0]
        h = np.zeros((batch_size, hidden_size))
        hidden_states = np.zeros((batch_size, sequence_length + 1, hidden_size))
        hidden_states[:, 0, :] = h

        for t in range(sequence_length):
            h = np.tanh(
                X[:, t, :] @ self.params["Wx"]
                + h @ self.params["Wh"]
                + self.params["bh"]
            )
            hidden_states[:, t + 1, :] = h

        logits = h @ self.params["Wy"] + self.params["by"]
        logits -= logits.max(axis=1, keepdims=True)
        probabilities = np.exp(logits)
        probabilities /= probabilities.sum(axis=1, keepdims=True)
        loss = -np.mean(np.log(probabilities[np.arange(batch_size), y] + 1e-12))

        grads = {name: np.zeros_like(value) for name, value in self.params.items()}
        dh_logits = probabilities
        dh_logits[np.arange(batch_size), y] -= 1.0
        dh_logits /= batch_size

        grads["Wy"] = h.T @ dh_logits
        grads["by"] = dh_logits.sum(axis=0, keepdims=True)
        dh = dh_logits @ self.params["Wy"].T

        for t in reversed(range(sequence_length)):
            h_prev = hidden_states[:, t, :]
            h_current = hidden_states[:, t + 1, :]
            da = dh * (1.0 - h_current ** 2)
            grads["Wx"] += X[:, t, :].T @ da
            grads["Wh"] += h_prev.T @ da
            grads["bh"] += da.sum(axis=0, keepdims=True)
            dh = da @ self.params["Wh"].T

        return loss, grads

    def train(self, X, y, epochs, learning_rate, X_val=None, y_val=None):
        history = {"train_loss": [], "train_acc": [], "val_acc": []}
        for epoch in range(1, epochs + 1):
            loss, grads = self.loss_and_grads(X, y)
            for name in self.params:
                self.params[name] -= learning_rate * grads[name]

            train_predictions = self.predict(X)
            train_acc = np.mean(train_predictions == y)
            history["train_loss"].append(loss)
            history["train_acc"].append(train_acc)

            if X_val is not None:
                history["val_acc"].append(np.mean(self.predict(X_val) == y_val))
            if epoch == 1 or epoch % 50 == 0:
                suffix = ""
                if X_val is not None:
                    suffix = f", val_acc={history['val_acc'][-1]:.4f}"
                print(f"Epoch {epoch}/{epochs}: loss={loss:.4f}, train_acc={train_acc:.4f}{suffix}")
        return history

    def predict(self, X):
        return self.forward(X).argmax(axis=1)


def numerical_gradient_check(model, X, y, epsilon=1e-5):
    loss, analytic = model.loss_and_grads(X, y)
    relative_errors = []
    checked = 0

    for name, value in model.params.items():
        num_entries = min(value.size, 3)
        flat = value.reshape(-1)
        analytic_flat = analytic[name].reshape(-1)
        for index in range(num_entries):
            original = flat[index]
            flat[index] = original + epsilon
            plus = model.loss_and_grads(X, y)[0]
            flat[index] = original - epsilon
            minus = model.loss_and_grads(X, y)[0]
            flat[index] = original
            numerical = (plus - minus) / (2 * epsilon)
            denominator = abs(numerical) + abs(analytic_flat[index]) + 1e-12
            relative_errors.append(abs(numerical - analytic_flat[index]) / denominator)
            checked += 1
    print(f"Numerical gradient check: {checked} parameters checked")
    print(f"Maximum relative error: {max(relative_errors):.3e}")
    print("Loss used for gradient check:", f"{loss:.6f}")


def generate_demo_data(num_samples=240, sequence_length=20, input_size=13, num_classes=10, seed=SEED):
    rng = np.random.default_rng(seed)
    X = np.empty((num_samples, sequence_length, input_size), dtype=np.float64)
    y = np.repeat(np.arange(num_classes), num_samples // num_classes)
    rng.shuffle(y)
    for i, label in enumerate(y):
        time = np.arange(sequence_length)
        base = np.sin((time[:, None] / sequence_length) * np.pi * (label + 1) + np.arange(input_size)[None, :] * 0.23)
        base += 0.15 * np.cos((time[:, None] * 0.35) + np.arange(input_size)[None, :] * 0.41)
        X[i] = base + 0.08 * rng.normal(size=(sequence_length, input_size))
    return X, y


def load_npz(path, sequence_length):
    data = np.load(path)
    if "X" not in data or "y" not in data:
        raise ValueError("The NPZ file must contain X (N, T, D) and y (N,) arrays.")
    X = np.asarray(data["X"], dtype=np.float64)
    y = np.asarray(data["y"], dtype=np.int64).reshape(-1)
    if X.ndim != 3:
        raise ValueError("X must have shape (N, T, D).")
    if X.shape[0] != y.shape[0]:
        raise ValueError("X and y have different sample counts.")
    current_length = X.shape[1]
    if current_length < sequence_length:
        X = np.pad(X, ((0, 0), (0, sequence_length - current_length), (0, 0)))
    elif current_length > sequence_length:
        X = X[:, :sequence_length, :]
    X = (X - X.mean(axis=(0, 1), keepdims=True)) / (X.std(axis=(0, 1), keepdims=True) + 1e-8)
    unique_labels = np.unique(y)
    label_map = {label: index for index, label in enumerate(unique_labels)}
    y = np.array([label_map[label] for label in y], dtype=np.int64)
    return X, y


def plot_training(history):
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    axes[0].plot(history["train_loss"], label="Training")
    axes[0].set(title="Training loss", xlabel="Epoch", ylabel="Cross entropy")
    axes[1].plot(history["train_acc"], label="Training")
    if history["val_acc"]:
        axes[1].plot(history["val_acc"], label="Validation")
    axes[1].set(title="Accuracy", xlabel="Epoch", ylabel="Accuracy")
    axes[1].legend()
    axes[0].legend()
    plt.tight_layout()
    plt.savefig("rnn_training_curves.png", dpi=150)


def plot_hidden_states(model, X, y, class_names):
    probabilities, hidden_states = model.forward(X, cache_hidden=True)
    rows = 2
    cols = int(np.ceil(len(class_names) / rows))
    fig, axes = plt.subplots(rows, cols, figsize=(3 * cols, 6))
    axes = np.array(axes).reshape(-1)
    for label in range(len(class_names)):
        indices = np.flatnonzero(y == label)
        if len(indices) == 0:
            axes[label].axis("off")
            continue
        index = indices[0]
        ax = axes.flat[label]
        ax.plot(hidden_states[index, :, :8])
        ax.set_title(class_names[label])
        ax.set_xlabel("Time")
        ax.set_ylabel("Hidden activation")
    for ax in axes[len(class_names):]:
        ax.axis("off")
    plt.tight_layout()
    plt.savefig("rnn_hidden_states.png", dpi=150)


def main():
    args = parse_args()
    np.random.seed(args.seed)

    if args.generate_demo:
        X, y = generate_demo_data(
            num_samples=240,
            sequence_length=args.sequence_length,
            input_size=13,
            num_classes=10,
            seed=args.seed,
        )
        class_names = [str(i) for i in range(10)]
        print("Using generated MFCC-like spoken-digit demonstration sequences.")
    elif args.data:
        X, y = load_npz(args.data, args.sequence_length)
        class_names = [str(i) for i in sorted(np.unique(y))]
        print(f"Loaded prepared MFCC sequences: {X.shape}")
    else:
        raise ValueError("Provide --generate-demo or --data <prepared-mfcc.npz>")

    indices = np.random.default_rng(args.seed).permutation(len(X))
    split = int(0.8 * len(X))
    train_indices = indices[:split]
    val_indices = indices[split:]
    X_train, y_train = X[train_indices], y[train_indices]
    X_val, y_val = X[val_indices], y[val_indices]

    num_classes = len(np.unique(y))
    model = NumPyRNN(X.shape[2], args.hidden_size, num_classes, seed=args.seed)
    print("\nNumerical gradient verification")
    numerical_gradient_check(model, X_train[:8], y_train[:8])

    print("\nTraining NumPy RNN")
    history = model.train(
        X_train,
        y_train,
        epochs=args.epochs,
        learning_rate=args.learning_rate,
        X_val=X_val,
        y_val=y_val,
    )
    train_acc = np.mean(model.predict(X_train) == y_train)
    val_acc = np.mean(model.predict(X_val) == y_val)
    print(f"\nFinal train accuracy: {train_acc:.4f}")
    print(f"Final validation accuracy: {val_acc:.4f}")

    plot_training(history)
    plot_hidden_states(model, X_val, y_val, class_names)


if __name__ == "__main__":
    main()
