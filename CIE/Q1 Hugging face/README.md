# Q1 — Hugging Face and CNN Fundamentals

This project explores Hugging Face Hub metadata and core convolutional neural network concepts, then trains and evaluates a basic CNN on CIFAR-10.

## What the program covers

- Reads the public CIFAR-10 dataset card and a reference ResNet-18 model card from Hugging Face Hub.
- Implements single-channel 2D convolution and max-pooling in NumPy and checks the results against PyTorch.
- Demonstrates how kernel size, stride, and padding affect convolution output dimensions.
- Loads reproducible train, validation, and test subsets of CIFAR-10 from Hugging Face Datasets.
- Trains a basic CNN and restores the checkpoint with the best validation accuracy.
- Reports test and per-class accuracy, plots learning curves and a confusion matrix, and visualizes sample predictions.

## Project files

```text
Q1 Hugging face/
├── hugging_face_cnn.py
├── README.md
├── requirements.txt
└── .gitignore
```

## Requirements and setup

- Python 3.9 or newer
- PyTorch (CUDA is optional; the program selects CUDA when available)
- Internet access to download the public dataset and read Hub cards on the first run

Create and activate a virtual environment, then install dependencies:

```bash
python -m venv .venv
python -m pip install -r requirements.txt
```

Run the program from this directory:

```bash
python hugging_face_cnn.py
```

The script downloads and caches CIFAR-10 through Hugging Face Datasets. It trains on 10,000 images, validates on 2,000, tests on 2,000, and runs for 20 epochs. Training time depends on the available hardware. The program displays plots and saves `conv_exploration.png`, `learning_curves.png`, `confusion_matrix.png`, and `example_predictions.png` in the current working directory. These generated images and downloaded data are excluded from Git.

## Reproducibility

Python, NumPy, and PyTorch seeds are set to 42, and the same seed is used to shuffle the dataset splits. Results may still vary across hardware, library versions, and nondeterministic operations. Record observed metrics from an actual run; this repository does not claim pre-measured accuracy values.
