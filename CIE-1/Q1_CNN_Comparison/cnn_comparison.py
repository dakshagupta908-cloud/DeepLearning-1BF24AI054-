import torch
import torch.nn as nn
import torch.optim as optim
import torchvision
import torchvision.transforms as transforms
import matplotlib.pyplot as plt
import numpy as np

import torch.nn.functional as F

from torch.utils.data import DataLoader, Subset
from torchvision.models import mobilenet_v2, MobileNet_V2_Weights


# =====================================================
# 1. SETTINGS
# =====================================================

torch.manual_seed(42)
np.random.seed(42)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("Using device:", device)

BATCH_SIZE = 64
EPOCHS = 3

TRAIN_SIZE = 3000
TEST_SIZE = 1000

NUM_CLASSES = 10

classes = [
    "airplane", "automobile", "bird", "cat", "deer",
    "dog", "frog", "horse", "ship", "truck"
]


# =====================================================
# 2. DATA AUGMENTATION AND PREPROCESSING
# =====================================================

train_transform = transforms.Compose([
    transforms.RandomCrop(32, padding=4),
    transforms.RandomHorizontalFlip(),
    transforms.Resize((96, 96)),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225]
    )
])

test_transform = transforms.Compose([
    transforms.Resize((96, 96)),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225]
    )
])


# Download CIFAR-10
train_dataset = torchvision.datasets.CIFAR10(
    root="./data",
    train=True,
    download=True,
    transform=train_transform
)

test_dataset = torchvision.datasets.CIFAR10(
    root="./data",
    train=False,
    download=True,
    transform=test_transform
)


# Select random subsets
train_indices = torch.randperm(
    len(train_dataset)
)[:TRAIN_SIZE].tolist()

test_indices = torch.randperm(
    len(test_dataset)
)[:TEST_SIZE].tolist()

train_dataset = Subset(train_dataset, train_indices)
test_dataset = Subset(test_dataset, test_indices)


train_loader = DataLoader(
    train_dataset,
    batch_size=BATCH_SIZE,
    shuffle=True,
    num_workers=0
)

test_loader = DataLoader(
    test_dataset,
    batch_size=BATCH_SIZE,
    shuffle=False,
    num_workers=0
)


# =====================================================
# 3. PLAIN CNN
# =====================================================

class PlainCNN(nn.Module):

    def __init__(self):
        super().__init__()

        self.features = nn.Sequential(

            # Block 1
            nn.Conv2d(3, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(),
            nn.MaxPool2d(2),

            # Block 2
            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(),
            nn.MaxPool2d(2),

            # Block 3
            nn.Conv2d(64, 128, kernel_size=3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(),

            nn.AdaptiveAvgPool2d((1, 1))
        )

        self.fc = nn.Linear(128, NUM_CLASSES)

    def forward(self, x):

        x = self.features(x)
        x = torch.flatten(x, 1)
        x = self.fc(x)

        return x


# =====================================================
# 4. RESIDUAL BLOCK
# =====================================================

class ResidualBlock(nn.Module):

    def __init__(self, channels):
        super().__init__()

        self.conv1 = nn.Conv2d(
            channels, channels,
            kernel_size=3,
            padding=1,
            bias=False
        )

        self.bn1 = nn.BatchNorm2d(channels)

        self.conv2 = nn.Conv2d(
            channels, channels,
            kernel_size=3,
            padding=1,
            bias=False
        )

        self.bn2 = nn.BatchNorm2d(channels)

        self.relu = nn.ReLU()

    def forward(self, x):

        identity = x

        out = self.conv1(x)
        out = self.bn1(out)
        out = self.relu(out)

        out = self.conv2(out)
        out = self.bn2(out)

        # Residual / skip connection
        out = out + identity

        out = self.relu(out)

        return out


# =====================================================
# 5. RESIDUAL CNN
# =====================================================

class ResidualCNN(nn.Module):

    def __init__(self):
        super().__init__()

        self.start = nn.Sequential(
            nn.Conv2d(3, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(),
            nn.MaxPool2d(2)
        )

        self.block1 = ResidualBlock(32)

        self.downsample = nn.Sequential(
            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(),
            nn.MaxPool2d(2)
        )

        self.block2 = ResidualBlock(64)

        self.end = nn.Sequential(
            nn.Conv2d(64, 128, kernel_size=3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(),
            nn.AdaptiveAvgPool2d((1, 1))
        )

        self.fc = nn.Linear(128, NUM_CLASSES)

    def forward(self, x):

        x = self.start(x)

        x = self.block1(x)

        x = self.downsample(x)

        x = self.block2(x)

        x = self.end(x)

        x = torch.flatten(x, 1)

        x = self.fc(x)

        return x


# =====================================================
# 6. TRAINING AND EVALUATION FUNCTION
# =====================================================

def train_model(model, train_loader, test_loader,
                epochs=EPOCHS, lr=0.001):

    model = model.to(device)

    criterion = nn.CrossEntropyLoss()

    optimizer = optim.Adam(
        filter(lambda p: p.requires_grad, model.parameters()),
        lr=lr
    )

    history = {
        "train_loss": [],
        "test_acc": []
    }

    for epoch in range(epochs):

        # Training
        model.train()

        # Keep frozen MobileNet features in evaluation mode
        if model.__class__.__name__ == "MobileNetV2":

            model.features.eval()

            # Train the last feature block only if fine-tuning
            if any(
                p.requires_grad
                for p in model.features[-1].parameters()
            ):
                model.features[-1].train()

        running_loss = 0.0

        for images, labels in train_loader:

            images = images.to(device)
            labels = labels.to(device)

            optimizer.zero_grad()

            outputs = model(images)

            loss = criterion(outputs, labels)

            loss.backward()

            optimizer.step()

            running_loss += loss.item()

        avg_loss = running_loss / len(train_loader)

        # Evaluation
        model.eval()

        correct = 0
        total = 0

        with torch.no_grad():

            for images, labels in test_loader:

                images = images.to(device)
                labels = labels.to(device)

                outputs = model(images)

                predicted = outputs.argmax(dim=1)

                total += labels.size(0)

                correct += (
                    predicted == labels
                ).sum().item()

        accuracy = 100 * correct / total

        history["train_loss"].append(avg_loss)
        history["test_acc"].append(accuracy)

        print(
            f"Epoch [{epoch + 1}/{epochs}] "
            f"Loss: {avg_loss:.4f} "
            f"Test Accuracy: {accuracy:.2f}%"
        )

    return model, history


# =====================================================
# 7. TRAIN PLAIN CNN
# =====================================================

print("\nTraining Plain CNN")

plain_model = PlainCNN()

plain_model, plain_history = train_model(
    plain_model,
    train_loader,
    test_loader
)


# =====================================================
# 8. TRAIN RESIDUAL CNN
# =====================================================

print("\nTraining Residual CNN")

residual_model = ResidualCNN()

residual_model, residual_history = train_model(
    residual_model,
    train_loader,
    test_loader
)


# =====================================================
# 9. PLOT CNN ACCURACY COMPARISON
# =====================================================

plt.figure(figsize=(8, 5))

plt.plot(
    range(1, EPOCHS + 1),
    plain_history["test_acc"],
    marker="o",
    label="Plain CNN"
)

plt.plot(
    range(1, EPOCHS + 1),
    residual_history["test_acc"],
    marker="o",
    label="Residual CNN"
)

plt.xlabel("Epoch")
plt.ylabel("Test Accuracy (%)")
plt.title("Plain CNN vs Residual CNN")
plt.legend()
plt.grid()

plt.show()


# =====================================================
# 10. PRETRAINED MOBILENETV2
# =====================================================

def create_mobilenet(mode="frozen"):

    weights = MobileNet_V2_Weights.DEFAULT

    model = mobilenet_v2(weights=weights)

    # Freeze all pretrained feature layers
    for param in model.features.parameters():
        param.requires_grad = False

    # Partial fine-tuning
    if mode == "partial":

        for param in model.features[-1].parameters():
            param.requires_grad = True

    # Replace classifier for CIFAR-10
    model.classifier[1] = nn.Linear(
        model.classifier[1].in_features,
        NUM_CLASSES
    )

    return model


# =====================================================
# 11. FROZEN FEATURE EXTRACTION
# =====================================================

print("\nTraining MobileNetV2 - Frozen Features")

frozen_model = create_mobilenet("frozen")

frozen_model, frozen_history = train_model(
    frozen_model,
    train_loader,
    test_loader,
    lr=0.001
)


# =====================================================
# 12. PARTIAL FINE-TUNING
# =====================================================

print("\nTraining MobileNetV2 - Partial Fine-Tuning")

fine_model = create_mobilenet("partial")

fine_model, fine_history = train_model(
    fine_model,
    train_loader,
    test_loader,
    lr=0.0001
)


# =====================================================
# 13. PLOT TRANSFER LEARNING COMPARISON
# =====================================================

plt.figure(figsize=(8, 5))

plt.plot(
    range(1, EPOCHS + 1),
    frozen_history["test_acc"],
    marker="o",
    label="Frozen Feature Extraction"
)

plt.plot(
    range(1, EPOCHS + 1),
    fine_history["test_acc"],
    marker="o",
    label="Partial Fine-Tuning"
)

plt.xlabel("Epoch")
plt.ylabel("Test Accuracy (%)")
plt.title("MobileNetV2 Transfer Learning Comparison")
plt.legend()
plt.grid()

plt.show()


# =====================================================
# 14. FEATURE MAP VISUALIZATION
# =====================================================

def show_feature_maps(model, image):

    model.eval()

    # Select a convolution layer
    if model.__class__.__name__ == "MobileNetV2":

        layer = model.features[2]

    elif isinstance(model, PlainCNN):

        layer = model.features[0]

    else:

        layer = model.start[0]

    activation = {}

    def hook_fn(module, inputs, output):

        activation["features"] = output.detach()

    hook = layer.register_forward_hook(hook_fn)

    with torch.no_grad():

        model(image.unsqueeze(0).to(device))

    hook.remove()

    fmap = activation["features"][0]

    # Display first 8 feature maps
    fmap = fmap[:8].cpu()

    fig, axes = plt.subplots(
        1, 8, figsize=(16, 3)
    )

    for i, ax in enumerate(axes):

        ax.imshow(fmap[i], cmap="viridis")

        ax.set_title(f"Map {i + 1}")

        ax.axis("off")

    plt.suptitle("CNN Feature Maps")

    plt.tight_layout()

    plt.show()


# =====================================================
# 15. GRAD-CAM
# =====================================================

def grad_cam(model, image, target_layer):

    model.eval()

    image_batch = image.unsqueeze(0).to(device)

    activations = {}
    gradients = {}

    # Forward hook
    def forward_hook(module, inputs, output):

        activations["value"] = output

        # Capture gradients directly from output tensor
        output.register_hook(
            lambda grad: gradients.update(
                {"value": grad}
            )
        )

    hook = target_layer.register_forward_hook(
        forward_hook
    )

    # Forward pass
    output = model(image_batch)

    predicted_class = output.argmax(dim=1).item()

    # Backward pass
    model.zero_grad()

    output[0, predicted_class].backward()

    # Extract activations and gradients
    act = activations["value"][0]

    grad = gradients["value"][0]

    # Average gradients spatially
    weights = grad.mean(
        dim=(1, 2),
        keepdim=True
    )

    # Weighted sum of feature maps
    cam = (weights * act).sum(dim=0)

    cam = torch.relu(cam)

    # Normalize
    cam = cam - cam.min()

    cam = cam / (cam.max() + 1e-8)

    # Resize CAM to image dimensions
    cam = F.interpolate(
        cam.unsqueeze(0).unsqueeze(0),
        size=(96, 96),
        mode="bilinear",
        align_corners=False
    )

    cam = cam.squeeze().detach().cpu().numpy()

    hook.remove()

    return cam, predicted_class


# =====================================================
# 16. DISPLAY FEATURE MAPS
# =====================================================

image, label = test_dataset[0]

show_feature_maps(
    frozen_model,
    image
)


# =====================================================
# 17. DISPLAY GRAD-CAM EXPLANATION
# =====================================================

# Last convolution layer of MobileNetV2
target_layer = fine_model.features[-1][0]

cam, predicted_class = grad_cam(
    fine_model,
    image,
    target_layer
)

# Convert normalized image to display format
mean = np.array([0.485, 0.456, 0.406])

std = np.array([0.229, 0.224, 0.225])

img = image.permute(1, 2, 0).cpu().numpy()

img = img * std + mean

img = np.clip(img, 0, 1)


# Plot original image and Grad-CAM
plt.figure(figsize=(10, 5))

plt.subplot(1, 2, 1)

plt.imshow(img)

plt.title(
    f"Actual: {classes[label]}"
)

plt.axis("off")


plt.subplot(1, 2, 2)

plt.imshow(img)

plt.imshow(
    cam,
    cmap="jet",
    alpha=0.5
)

plt.title(
    f"Predicted: {classes[predicted_class]}"
)

plt.axis("off")

plt.tight_layout()

plt.show()


# =====================================================
# 18. FINAL RESULTS
# =====================================================

print("\nFinal Test Accuracy")

print(
    "Plain CNN:",
    f"{plain_history['test_acc'][-1]:.2f}%"
)

print(
    "Residual CNN:",
    f"{residual_history['test_acc'][-1]:.2f}%"
)

print(
    "MobileNetV2 Frozen:",
    f"{frozen_history['test_acc'][-1]:.2f}%"
)

print(
    "MobileNetV2 Fine-tuned:",
    f"{fine_history['test_acc'][-1]:.2f}%"
)