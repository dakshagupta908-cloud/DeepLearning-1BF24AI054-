# Q3 — Text CNN and NumPy RNN

**Course:** Deep Learning CIE  
**Student:** 1BF24AI054

This project contains two implementations:

1. **Text CNNs for AG News** — compares a mean-pooled embedding baseline with a multi-kernel 1D CNN and a character–word feature-fusion extension.
2. **NumPy RNN for MFCC sequences** — implements a basic recurrent network and BPTT from scratch, including numerical gradient checking and hidden-state visualization.

## Project structure

```text
Q3 Text and Sequence Models/
├── agnews_cnn.py
├── requirements.txt
├── numpy_rnn.py
├── README.md
└── results/
    └── README.md
```

## 1. AG News text classification

Run:

```bash
python agnews_cnn.py
```

The script:

- Downloads and splits the AG News training/test data.
- Builds a vocabulary and fixed-length word and character representations.
- Trains three configurations:
  - **Mean embedding baseline**: mean pooling followed by a linear classifier.
  - **Multi-kernel CNN**: concatenated Conv1D features for kernel widths 3, 4, and 5.
  - **Character–word fusion**: the multi-kernel CNN plus a character Conv1D branch.
- Reports validation/test accuracy, learning curves, and confusion matrices.
- Performs a spelling-error robustness test by randomly corrupting test text.
- Performs a fusion ablation by removing the character branch.

Default settings use a 10,000-example training subset, 2,000 validation examples, 2,000 test examples, 100-dimensional embeddings, and five epochs so the experiment can run on modest hardware. Increase `--train-size`, `--epochs`, and `--embed-dim` for fuller experiments.

## Student-designed extension

**Character–word feature fusion** combines a word n-gram CNN representation with a character n-gram CNN representation. Character features make the model less dependent on exact word spelling and can recognize subword or misspelled patterns.

The ablation trains the same multi-kernel word CNN with character features disabled. The reported character ablation accuracy difference is therefore the contribution of character fusion under the same data, vocabulary, initialization seed, and training schedule.

## 2. NumPy RNN and BPTT

Run the synthetic digit-sequence demonstration:

```bash
python numpy_rnn.py --generate-demo
```

Run prepared MFCC sequences:

```bash
python numpy_rnn.py --data spoken_digits_mfcc.npz
```

The NumPy script expects an `.npz` file containing:

- `X`: floating-point array with shape `(N, T, D)`
- `y`: integer class array with shape `(N,)`

The script performs:

- A forward pass with `h_t = tanh(W_x x_t + W_h h_{t-1} + b_h)`.
- Mean cross-entropy training with softmax at the final hidden state.
- Backpropagation through time to obtain gradients for all parameters.
- Central-difference numerical gradient checks on small weight subsets.
- Train/validation accuracy curves and per-class classification output.
- Hidden-state evolution plots for one example from each class.

For real spoken digits, prepare MFCC features using Librosa or Torchaudio, save fixed-length sequences as `X` and labels as `y`, and pass the file through `--data`. Padding/truncating is handled to `--sequence-length` if all sequences do not have the same length.

## Reproducibility

The scripts set NumPy and PyTorch random seeds. Results can vary slightly across library versions and hardware. Save the printed accuracy and generated figures in `results/` when preparing the final report.
