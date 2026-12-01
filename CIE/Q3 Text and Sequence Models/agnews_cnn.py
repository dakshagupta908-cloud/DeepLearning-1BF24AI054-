import argparse
import random
import re

import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
from datasets import load_dataset
from sklearn.metrics import ConfusionMatrixDisplay, confusion_matrix
from torch.utils.data import DataLoader, TensorDataset


SEED = 42
CLASS_NAMES = ["World", "Sports", "Business", "Science"]
WORD_RE = re.compile(r"[A-Za-z0-9]+")


def parse_args():
    parser = argparse.ArgumentParser(description="AG News text CNN comparison")
    parser.add_argument("--train-size", type=int, default=10000)
    parser.add_argument("--val-size", type=int, default=2000)
    parser.add_argument("--test-size", type=int, default=2000)
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--embed-dim", type=int, default=100)
    parser.add_argument("--max-length", type=int, default=80)
    parser.add_argument("--max-chars", type=int, default=600)
    parser.add_argument("--vocab-size", type=int, default=30000)
    parser.add_argument("--seed", type=int, default=SEED)
    parser.add_argument("--corruption", type=float, default=0.10)
    return parser.parse_args()


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def tokenize(text):
    return WORD_RE.findall(text.lower())


def corrupt_spelling(text, probability, rng):
    words = tokenize(text)
    for i, word in enumerate(words):
        if len(word) < 4 or rng.random() >= probability:
            continue
        position = rng.randint(0, len(word) - 1)
        operation = rng.choice(["delete", "replace"])
        if operation == "delete":
            word = word[:position] + word[position + 1:]
        else:
            replacement = rng.choice("abcdefghijklmnopqrstuvwxyz")
            word = word[:position] + replacement + word[position + 1:]
        words[i] = word
    return " ".join(words)


def encode_words(texts, vocab, max_length):
    encoded = np.zeros((len(texts), max_length), dtype=np.int64)
    for i, text in enumerate(texts):
        ids = [vocab.get(token, 1) for token in tokenize(text)]
        ids = ids[:max_length]
        if ids:
            encoded[i, :len(ids)] = ids
    return encoded


def encode_chars(texts, max_chars):
    encoded = np.zeros((len(texts), max_chars), dtype=np.int64)
    char_to_id = {chr(i): i - 31 for i in range(32, 127)}
    for i, text in enumerate(texts):
        ids = [char_to_id.get(c.lower(), 0) for c in text if c.lower() in char_to_id][:max_chars]
        if ids:
            encoded[i, :len(ids)] = ids
    return encoded


class MeanEmbeddingBaseline(nn.Module):
    def __init__(self, vocab_size, embed_dim, num_classes):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, embed_dim, padding_idx=0)
        self.classifier = nn.Linear(embed_dim, num_classes)

    def forward(self, word_ids, char_ids=None):
        mask = word_ids.ne(0).unsqueeze(-1)
        embedded = self.embedding(word_ids)
        pooled = (embedded * mask).sum(1) / mask.sum(1).clamp_min(1)
        return self.classifier(pooled)


class TextCNN(nn.Module):
    def __init__(self, vocab_size, embed_dim, num_classes, use_chars=False):
        super().__init__()
        self.use_chars = use_chars
        self.embedding = nn.Embedding(vocab_size, embed_dim, padding_idx=0)
        self.word_convs = nn.ModuleList([
            nn.Conv1d(embed_dim, 128, kernel_size=k) for k in (3, 4, 5)
        ])
        feature_size = 128 * 3
        if use_chars:
            self.char_embedding = nn.Embedding(96, 32, padding_idx=0)
            self.char_conv = nn.Conv1d(32, 128, kernel_size=5)
            feature_size += 128
        self.classifier = nn.Linear(feature_size, num_classes)

    def forward(self, word_ids, char_ids=None):
        word_features = self.embedding(word_ids).transpose(1, 2)
        branches = [torch.relu(conv(word_features)).amax(dim=2) for conv in self.word_convs]
        if self.use_chars:
            char_features = self.char_embedding(char_ids).transpose(1, 2)
            branches.append(torch.relu(self.char_conv(char_features)).amax(dim=2))
        features = torch.cat(branches, dim=1)
        return self.classifier(features)


def train_and_evaluate(model, train_loader, val_loader, test_loader, epochs, device):
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
    history = {"train_loss": [], "val_acc": []}
    best_state = None
    best_val = -1.0

    for epoch in range(1, epochs + 1):
        model.train()
        running_loss = 0.0
        for word_ids, char_ids, labels in train_loader:
            word_ids, char_ids, labels = word_ids.to(device), char_ids.to(device), labels.to(device)
            optimizer.zero_grad()
            loss = criterion(model(word_ids, char_ids), labels)
            loss.backward()
            optimizer.step()
            running_loss += loss.item() * labels.size(0)

        val_acc, _ = evaluate(model, val_loader, device)
        history["train_loss"].append(running_loss / len(train_loader.dataset))
        history["val_acc"].append(val_acc)
        if val_acc > best_val:
            best_val = val_acc
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        print(f"Epoch {epoch}/{epochs}: loss={history['train_loss'][-1]:.4f}, val_acc={val_acc:.4f}")

    model.load_state_dict(best_state)
    test_acc, predictions = evaluate(model, test_loader, device)
    return test_acc, predictions, history


def evaluate(model, loader, device):
    model.eval()
    correct = 0
    all_predictions = []
    all_labels = []
    with torch.no_grad():
        for word_ids, char_ids, labels in loader:
            word_ids, char_ids = word_ids.to(device), char_ids.to(device)
            predicted = model(word_ids, char_ids).argmax(1).cpu()
            all_predictions.extend(predicted.tolist())
            all_labels.extend(labels.tolist())
            correct += (predicted == labels).sum().item()
    return correct / len(loader.dataset), (all_predictions, all_labels)


def plot_results(histories, y_true, predictions, title_prefix):
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    for name, history in histories.items():
        axes[0].plot(history["train_loss"], label=name)
        axes[1].plot(history["val_acc"], label=name)
    axes[0].set(title="Training loss", xlabel="Epoch", ylabel="Loss")
    axes[1].set(title="Validation accuracy", xlabel="Epoch", ylabel="Accuracy")
    axes[0].legend()
    axes[1].legend()
    plt.tight_layout()
    plt.savefig("agnews_learning_curves.png", dpi=150)

    cm = confusion_matrix(y_true, predictions)
    fig, ax = plt.subplots(figsize=(7, 6))
    ConfusionMatrixDisplay(cm, display_labels=CLASS_NAMES).plot(ax=ax, cmap="Blues", colorbar=False)
    ax.set_title(title_prefix + " confusion matrix")
    plt.tight_layout()
    plt.savefig("agnews_confusion_matrix.png", dpi=150)


def main():
    args = parse_args()
    set_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("Using device:", device)

    dataset = load_dataset("ag_news")
    train_pool = dataset["train"].shuffle(seed=args.seed)
    train_text = train_pool["text"][:args.train_size]
    train_labels = np.array(train_pool["label"][:args.train_size], dtype=np.int64)

    test_pool = dataset["test"].shuffle(seed=args.seed)
    test_text = test_pool["text"][:args.test_size]
    test_labels = np.array(test_pool["label"][:args.test_size], dtype=np.int64)
    val_text = train_text[-args.val_size:]
    val_labels = train_labels[-args.val_size:]
    train_text = train_text[:-args.val_size]
    train_labels = train_labels[:-args.val_size]

    frequency = {}
    for text in train_text:
        for token in tokenize(text):
            frequency[token] = frequency.get(token, 0) + 1
    sorted_tokens = sorted(frequency, key=lambda token: (-frequency[token], token))
    vocab = {"<pad>": 0, "<unk>": 1}
    for token in sorted_tokens[:args.vocab_size - 2]:
        if frequency[token] >= 2:
            vocab[token] = len(vocab)

    train_words = encode_words(train_text, vocab, args.max_length)
    val_words = encode_words(val_text, vocab, args.max_length)
    test_words = encode_words(test_text, vocab, args.max_length)
    train_chars = encode_chars(train_text, args.max_chars)
    val_chars = encode_chars(val_text, args.max_chars)
    test_chars = encode_chars(test_text, args.max_chars)

    def loader(words, chars, labels, shuffle=False):
        tensor_dataset = TensorDataset(torch.tensor(words), torch.tensor(chars), torch.tensor(labels))
        return DataLoader(tensor_dataset, batch_size=args.batch_size, shuffle=shuffle)

    train_loader = loader(train_words, train_chars, train_labels, shuffle=True)
    val_loader = loader(val_words, val_chars, val_labels)
    test_loader = loader(test_words, test_chars, test_labels)

    configurations = [
        ("Mean embedding", MeanEmbeddingBaseline(len(vocab), args.embed_dim, 4), False),
        ("Multi-kernel CNN", TextCNN(len(vocab), args.embed_dim, 4, use_chars=False), False),
        ("Character-word fusion", TextCNN(len(vocab), args.embed_dim, 4, use_chars=True), True),
    ]
    histories = {}
    results = {}
    predictions_for_plot = None
    labels_for_plot = None

    for name, model, is_fusion in configurations:
        print("\nTraining:", name)
        model = model.to(device)
        acc, predictions, history = train_and_evaluate(
            model, train_loader, val_loader, test_loader, args.epochs, device
        )
        print(f"{name} test accuracy: {acc:.4f}")
        results[name] = acc
        histories[name] = history
        if is_fusion:
            predictions_for_plot = predictions[0]
            labels_for_plot = predictions[1]

    plot_results(histories, labels_for_plot, predictions_for_plot, "Character-word fusion")

    rng = np.random.default_rng(args.seed)
    corrupt_prob = args.corruption
    corrupted_text = [corrupt_spelling(text, corrupt_prob, rng) for text in test_text]
    corrupted_words = encode_words(corrupted_text, vocab, args.max_length)
    corrupted_chars = encode_chars(corrupted_text, args.max_chars)
    corrupted_loader = loader(corrupted_words, corrupted_chars, test_labels)

    print(f"\nSpelling robustness (corruption probability={corrupt_prob:.2f})")
    for name in ("Multi-kernel CNN", "Character-word fusion"):
        model = (TextCNN(len(vocab), args.embed_dim, 4, use_chars=(name == "Character-word fusion"))).to(device)
        acc = None
        if name == "Multi-kernel CNN":
            train_acc = train_and_evaluate(model, train_loader, val_loader, test_loader, args.epochs, device)[0]
            acc = evaluate(model, corrupted_loader, device)[0]
        else:
            train_acc = train_and_evaluate(model, train_loader, val_loader, test_loader, args.epochs, device)[0]
            acc = evaluate(model, corrupted_loader, device)[0]
        print(f"{name}: clean={train_acc:.4f}, corrupted={acc:.4f}")

    print("\nAblation")
    fusion_acc = results["Character-word fusion"]
    word_cnn_acc = results["Multi-kernel CNN"]
    print(f"With character branch: {fusion_acc:.4f}")
    print(f"Without character branch: {word_cnn_acc:.4f}")
    print(f"Character contribution: {fusion_acc - word_cnn_acc:+.4f}")


if __name__ == "__main__":
    main()
