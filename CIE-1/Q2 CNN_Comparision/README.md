# CNN Comparison and Transfer Learning on CIFAR-10

**Course:** Deep Learning CIE

**Project:** CIE-1 — Q1 CNN Comparison

## Overview

This project compares conventional and residual convolutional networks with transfer-learning approaches for classifying images from the CIFAR-10 dataset. It trains and evaluates four configurations using one shared data pipeline:

1. A plain CNN with convolution, batch normalization, ReLU, and pooling layers.
2. A residual CNN whose residual blocks use identity skip connections.
3. ImageNet-pretrained MobileNetV2 used as a frozen feature extractor.
4. ImageNet-pretrained MobileNetV2 with its final feature block partially fine-tuned.

The script also plots test accuracy across epochs, visualizes intermediate feature maps, and produces a Grad-CAM heatmap for a MobileNetV2 prediction.

## Learning objectives

- Compare a plain CNN with a CNN that uses residual skip connections.
- Apply data augmentation and batch normalization during CNN training.
- Adapt an ImageNet-pretrained MobileNetV2 classifier to CIFAR-10.
- Compare frozen feature extraction with partial fine-tuning.
- Inspect learned activations and interpret a prediction with Grad-CAM.

## Project structure

```text
Q1_CNN_Comparison/
├── cnn_comparison.py
├── README.md
├── requirements.txt
├── .gitignore
├── results/
│   └── README.md
└── screenshots/
    └── README.md
```

## Requirements

- Python 3.9 or newer
- PyTorch and torchvision versions compatible with each other
- A CUDA-capable GPU is optional; the script automatically uses CUDA when available and otherwise runs on CPU

Install the Python dependencies:

```bash
python -m venv .venv
```

Activate the virtual environment, then run:

```bash
python -m pip install -r requirements.txt
```

## Run

From this directory, execute:

```bash
python cnn_comparison.py
```

The script downloads CIFAR-10 into a local `data/` directory and obtains the default pretrained MobileNetV2 weights through torchvision if they are not already cached. Neither dataset files nor model weights are part of this repository.

Training uses a randomly selected subset of 3,000 CIFAR-10 training images and 1,000 test images, with three epochs per model. The input images are resized to 96 × 96 for MobileNetV2. Training loss and test accuracy are printed for each epoch, and comparison plots and the visualization examples are displayed interactively.

> **Evaluation note:** The subset and epoch count are intentionally small for a manageable demonstration. The resulting accuracy is an exploratory comparison, not a benchmark of full-dataset performance. No scores are pre-reported here; run the program to obtain results in your environment.

## Method

### Data preparation

Training images receive random cropping, horizontal flipping, resizing, tensor conversion, and ImageNet-channel normalization. Test images are resized and normalized without augmentation. CIFAR-10 has ten classes: airplane, automobile, bird, cat, deer, dog, frog, horse, ship, and truck.

### Models

- **Plain CNN:** three convolutional stages, batch normalization, ReLU activations, pooling, global average pooling, and a ten-class output layer.
- **Residual CNN:** convolutional stages connected by identity residual blocks. The residual branch output is added to its input before the final activation.
- **MobileNetV2 frozen:** ImageNet-pretrained feature layers are frozen while the classifier is replaced and trained for ten CIFAR-10 classes.
- **MobileNetV2 partial fine-tuning:** the classifier and final feature block are trainable; earlier pretrained feature layers remain frozen. A lower learning rate is used for this configuration.

### Visual explanations

The feature-map visualization displays eight channels from an intermediate convolutional layer. Grad-CAM uses gradients from the last convolutional block of the partially fine-tuned MobileNetV2 to create a heatmap for the model's predicted class.

## Outputs

The script currently displays plots rather than saving them to disk. Use [results/README.md](results/README.md) to document measured results and [screenshots/README.md](screenshots/README.md) to add figures captured during a run.

## Reproducibility and limitations

Python and NumPy random seeds are set to 42. Results can still vary with software versions, hardware, and nondeterministic operations. The models are trained sequentially and use a small subset and short schedule; increase the training data and epochs for a more rigorous experiment, then record the exact settings and observed metrics.

## License and dataset

The CIFAR-10 dataset is downloaded from torchvision at runtime and remains local. Check the dataset and pretrained-weight terms applicable to your use. This project does not redistribute either.
