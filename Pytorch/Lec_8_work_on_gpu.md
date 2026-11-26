
# PyTorch – Training Neural Networks on GPU

## 1. Introduction & Motivation

In the previous session, an ANN model was trained on the **Fashion MNIST dataset** using a CPU and achieved approximately **83% accuracy**.

However, deep learning datasets are generally large, making CPU training slower.

**Why GPU Training?**

- **Faster Computation:** GPUs perform parallel computations efficiently.
    
- **Large Datasets:** GPUs make training on datasets containing thousands or millions of samples more practical.
    
- **Better Performance:** Faster training allows experimentation with larger datasets and model configurations.
    

> [!info] Core Concept  
> GPU accelerates neural network training by performing computationally intensive operations in parallel.

## 2. Setting Up GPU in Google Colab

Before training, we need to check whether a GPU is available.

### Checking GPU Availability

```
import torch

# Check GPU availability
print(torch.cuda.is_available())

# Check GPU name
if torch.cuda.is_available():
    print(torch.cuda.get_device_name(0))
```

### Defining the Device

```
device = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

print("Using device:", device)
```

- `cuda` → Uses NVIDIA GPU.
    
- `cpu` → Uses CPU if GPU is unavailable.
    

> [!tip] Remember  
> Always define a device variable so that the same code can run on both CPU and GPU.

## 3. Moving Model and Data to GPU

Creating a GPU device is not enough. Both the model and input data must be moved to the GPU.

### 3.1 Moving the Model

```
model = model.to(device)
```

### 3.2 Moving Training Data

Inside the training loop:

```
for batch_features, batch_labels in train_loader:

    batch_features = batch_features.to(device)
    batch_labels = batch_labels.to(device)
```

### 3.3 Moving Testing Data

```
for batch_features, batch_labels in test_loader:

    batch_features = batch_features.to(device)
    batch_labels = batch_labels.to(device)
```

> [!warning] Important  
> The model and input tensors must be on the same device. Otherwise, PyTorch will raise a device mismatch error.

### GPU Training Workflow

```mermaid
flowchart TD
    A["Load Dataset"] --> B["Create DataLoader"]
    B --> C["Define GPU Device"]
    C --> D["Move Model to GPU"]
    D --> E["Move Batch Data to GPU"]
    E --> F["Forward Pass"]
    F --> G["Calculate Loss"]
    G --> H["Backward Pass"]
    H --> I["Optimizer Step"]
    I --> J["Next Batch"]
    J --> E
```

## 4. GPU Training Optimization Techniques

### 4.1 Increasing Batch Size

Batch size determines how many samples are processed before updating model parameters.

Examples:

- Batch Size = 32
    
- Batch Size = 64
    
- Batch Size = 128
    

Increasing batch size can improve GPU utilization and training speed, depending on available GPU memory.

```
train_loader = DataLoader(
    train_dataset,
    batch_size=128,
    shuffle=True
)
```

### 4.2 Pin Memory

`pin_memory=True` helps speed up data transfer from CPU memory to GPU memory by using page-locked memory.

```
train_loader = DataLoader(
    train_dataset,
    batch_size=128,
    shuffle=True,
    pin_memory=True
)
```

**Benefits:**

- Faster CPU-to-GPU data transfer.
    
- More efficient GPU data loading.
    
- Particularly useful when training with large datasets.
    

> [!tip] Remember  
> `pin_memory=True` is particularly beneficial when using CUDA. It does not move data to the GPU automatically.

## 5. Training Results

The instructor compares the results of CPU and GPU training.

|Training Setup|Accuracy|
|---|---|
|CPU (Subset of Dataset)|83%|
|GPU (Full Dataset)|89%|

<mark>Improvement: Approximately 6 percentage points.</mark>

**Reason for Improvement:**

- The GPU version uses the full Fashion MNIST dataset.
    
- More training samples help the model learn better patterns.
    

> [!info] Important  
> The improvement is associated with using the full dataset, not simply switching from CPU to GPU. GPU primarily accelerates computation.

## 6. Complete PyTorch GPU Training Code

The following implementation combines GPU training with the Fashion MNIST ANN architecture.

### 6.1 Import Libraries

```
import torch
import torch.nn as nn
import torch.optim as optim

from torch.utils.data import DataLoader
from torchvision import datasets, transforms
```

### 6.2 Configure GPU

```
device = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

print("Device:", device)

if torch.cuda.is_available():
    print("GPU:", torch.cuda.get_device_name(0))
```

### 6.3 Load Fashion MNIST Dataset

```
transform = transforms.ToTensor()

train_dataset = datasets.FashionMNIST(
    root="./data",
    train=True,
    download=True,
    transform=transform
)

test_dataset = datasets.FashionMNIST(
    root="./data",
    train=False,
    download=True,
    transform=transform
)
```

`ToTensor()` converts image pixels into floating-point values in the range 0 to 1.

### 6.4 Create DataLoaders

```
batch_size = 128

train_loader = DataLoader(
    train_dataset,
    batch_size=batch_size,
    shuffle=True,
    pin_memory=(device.type == "cuda")
)

test_loader = DataLoader(
    test_dataset,
    batch_size=batch_size,
    shuffle=False,
    pin_memory=(device.type == "cuda")
)
```

### 6.5 Define ANN Model

**Architecture:**

- Input Layer: 784 neurons
    
- Hidden Layer 1: 128 neurons + ReLU
    
- Hidden Layer 2: 64 neurons + ReLU
    
- Output Layer: 10 neurons
    

```
class MyNeuralNet(nn.Module):

    def __init__(self):
        super().__init__()

        self.network = nn.Sequential(
            nn.Flatten(),
            nn.Linear(784, 128),
            nn.ReLU(),

            nn.Linear(128, 64),
            nn.ReLU(),

            nn.Linear(64, 10)
        )

    def forward(self, x):
        return self.network(x)


model = MyNeuralNet().to(device)
```

### 6.6 Define Loss and Optimizer

```
criterion = nn.CrossEntropyLoss()

optimizer = optim.SGD(
    model.parameters(),
    lr=0.01
)
```

### 6.7 Training Loop

```
epochs = 100

for epoch in range(epochs):

    model.train()
    total_loss = 0

    for batch_features, batch_labels in train_loader:

        # Move data to GPU
        batch_features = batch_features.to(device)
        batch_labels = batch_labels.to(device)

        # Clear gradients
        optimizer.zero_grad()

        # Forward pass
        outputs = model(batch_features)

        # Calculate loss
        loss = criterion(outputs, batch_labels)

        # Backward pass
        loss.backward()

        # Update parameters
        optimizer.step()

        total_loss += loss.item()

    avg_loss = total_loss / len(train_loader)

    print(
        f"Epoch [{epoch+1}/{epochs}], "
        f"Loss: {avg_loss:.4f}"
    )
```

### 6.8 Model Evaluation

```
model.eval()

correct = 0
total = 0

with torch.no_grad():

    for batch_features, batch_labels in test_loader:

        # Move data to GPU
        batch_features = batch_features.to(device)
        batch_labels = batch_labels.to(device)

        # Predictions
        outputs = model(batch_features)

        # Get predicted class
        _, predicted = torch.max(outputs, 1)

        total += batch_labels.size(0)

        correct += (predicted == batch_labels).sum().item()

accuracy = 100 * correct / total

print(f"Test Accuracy: {accuracy:.2f}%")
```

> [!success] Code Workflow
> 
> 1. Load the dataset.
>     
> 2. Create DataLoaders.
>     
> 3. Define the GPU device.
>     
> 4. Move the model and batches to GPU.
>     
> 5. Perform forward and backward passes.
>     
> 6. Update model parameters.
>     
> 7. Evaluate model accuracy.
>     

## 7. Further Improvements

The instructor discusses several techniques for improving model performance:

|Technique|Purpose|
|---|---|
|Advanced Optimizers|Experiment with Adam and RMSprop.|
|Weight Initialization|Improve initial model parameter values.|
|Regularization|Reduce overfitting.|
|Hyperparameter Tuning|Optimize learning rate, batch size and epochs.|

### Regularization Techniques

- **Dropout:** Randomly disables some neurons during training to reduce overfitting.
    
- **Batch Normalization:** Normalizes intermediate layer activations to improve training stability.