---

title: Convolutional Neural Network (CNN) with PyTorch  
tags:

- Deep-Learning
    
- PyTorch
    
- CNN
    
- Computer-Vision
    
- Fashion-MNIST
    

---

# Convolutional Neural Network (CNN) with PyTorch

> [!abstract] Core Concept  
> A **Convolutional Neural Network (CNN)** is a deep learning architecture specially designed for processing image data. It automatically extracts spatial features such as edges, textures, shapes, and patterns using convolution and pooling layers, then uses fully connected layers to classify the image.

## 1. Why CNN Instead of ANN?

In the previous Fashion MNIST implementation, we used an **Artificial Neural Network (ANN)**.

However, ANNs have certain limitations when working with images:

- Images contain spatial information, such as the relationship between neighbouring pixels.
    
- Flattening an image into a 1D vector loses its original spatial structure.
    
- ANNs do not naturally understand local patterns in images.
    
- A large number of parameters may be required when processing high-dimensional images.
    

**CNNs solve these problems** by preserving image structure and learning spatial features automatically.

|ANN|CNN|
|---|---|
|Primarily uses fully connected layers|Uses convolution and pooling layers|
|Requires flattened image input|Processes 2D image structure|
|Does not explicitly preserve spatial relationships|Learns spatial relationships|
|Often has more parameters for image inputs|Uses shared convolution filters|
|Less suitable for image feature extraction|Designed for image processing|

> [!success] Result  
> The basic CNN achieved approximately **92.6% test accuracy**, compared to approximately **90% with the previous ANN** on Fashion MNIST.

## 2. CNN Architecture

A CNN consists of two major stages:

1. **Feature Extraction:** Automatically learns important features from images.
    
2. **Classification:** Uses extracted features to predict the image class.
    

### 2.1 CNN Concept Map

```mermaid
mindmap
  root((CNN))
    Feature Extraction
      Convolution
        Filters
        Kernels
        Feature Maps
        Channels
      Pooling
        Max Pooling
        Spatial Reduction
    Classification
      Flatten
      Fully Connected Layers
      Output Layer
    Regularization
      Batch Normalization
      Dropout
    Training
      Forward Pass
      Loss Calculation
      Backpropagation
      Optimizer Update
```

### 2.2 Overall CNN Workflow

```mermaid
flowchart TD
    A["Input Image (1 × 28 × 28)"] --> B["Feature Extraction"]
    B --> C["Convolution Layers"]
    C --> D["Activation (ReLU)"]
    D --> E["Max Pooling"]
    E --> F["Flatten"]
    F --> G["Classification"]
    G --> H["Fully Connected Layers"]
    H --> I["Output Layer (10 Classes)"]
```

### 2.3 Feature Extraction

Feature extraction identifies useful patterns from an image.

It mainly uses two operations:

**A. Convolution Layer**

A convolution layer applies small filters (kernels) over an image to detect patterns.

- Detects edges, corners, textures, and shapes.
    
- Learns filters automatically during training.
    
- Uses shared weights, reducing the number of parameters.
    

Example: A 3×3 filter moves across the input image and generates a feature map.

**Important terms:**

|Term|Meaning|
|---|---|
|Filter / Kernel|Small matrix that extracts image features|
|Feature Map|Output produced after applying a filter|
|Channels|Number of feature maps produced by convolution|
|Stride|Number of pixels the filter moves at each step|
|Padding|Extra pixels added around the image boundary|

**B. Max Pooling Layer**

Max pooling reduces the spatial dimensions of feature maps while retaining important information.

For example, a 2×2 max-pooling operation selects the maximum value from each 2×2 region.

> [!tip] Why Max Pooling?
> 
> - Reduces computational cost.
>     
> - Reduces the spatial size of feature maps.
>     
> - Helps retain prominent features.
>     
> - Provides some tolerance to small changes in feature positions.
>     

### 2.4 Classification

After feature extraction, the CNN converts the feature maps into a format suitable for classification.

It uses:

1. **Flatten:** Converts multidimensional feature maps into a 1D vector.
    
2. **Fully Connected Layers:** Learn relationships between extracted features.
    
3. **Output Layer:** Produces scores for the 10 Fashion MNIST classes.
    

## 3. Fashion MNIST CNN Architecture

The video implements a CNN with two convolution-pooling blocks followed by fully connected layers.

### 3.1 Input Layer

Fashion MNIST contains grayscale images of size 28×28 pixels.

|Property|Value|
|---|---|
|Image height|28|
|Image width|28|
|Channels|1 (Grayscale)|
|Input shape|`(1, 28, 28)`|
|Output classes|10|

> [!info] Important  
> PyTorch CNN input generally follows the format:
> 
> `(Batch Size, Channels, Height, Width)`
> 
> For a single Fashion MNIST image, the shape is `(1, 28, 28)`. A batch of images has shape `(B, 1, 28, 28)`.

### 3.2 Feature Extraction Architecture

The feature extraction section contains two convolution and max-pooling blocks.

|Layer|Configuration|Output Shape (C, H, W)|
|---|---|---|
|Input|Grayscale image|1 × 28 × 28|
|Conv1|32 filters, 3×3|32 × 26 × 26|
|BatchNorm + ReLU|32 channels|32 × 26 × 26|
|MaxPool1|2×2|32 × 13 × 13|
|Conv2|64 filters, 3×3|64 × 11 × 11|
|BatchNorm + ReLU|64 channels|64 × 11 × 11|
|MaxPool2|2×2|64 × 5 × 5|

_Shapes assume convolution stride 1, padding 0, and max-pooling kernel and stride of 2._

After the second pooling layer, the output contains:

$$  
64 \times 5 \times 5 = 1600  
$$

Therefore, the flattened feature vector contains **1600 values**.

### 3.3 Classification Architecture

|Layer|Neurons|
|---|---|
|Flatten|1600|
|Fully Connected 1|128|
|Fully Connected 2|64|
|Output Layer|10|

The final output layer contains 10 neurons because Fashion MNIST has 10 categories.

### 3.4 Complete CNN Architecture

```mermaid
flowchart TD
    A["Input: 1 × 28 × 28"] --> B["Conv2D: 32 Filters, 3×3"]
    B --> C["BatchNorm + ReLU"]
    C --> D["MaxPool: 2×2"]
    D --> E["Conv2D: 64 Filters, 3×3"]
    E --> F["BatchNorm + ReLU"]
    F --> G["MaxPool: 2×2"]
    G --> H["Flatten: 1600"]
    H --> I["Linear: 128"]
    I --> J["ReLU + Dropout"]
    J --> K["Linear: 64"]
    K --> L["ReLU + Dropout"]
    L --> M["Output: 10 Classes"]
```

### 3.5 CNN Architecture as a Class Diagram

This diagram represents the relationship between the main CNN class and its feature extraction and classification components.

```
classDiagram
    class CNN {
        +Features features
        +Classify classify
        +forward(x)
    }

    class Features {
        +Conv2d conv1
        +BatchNorm2d bn1
        +ReLU relu1
        +MaxPool2d pool1
        +Conv2d conv2
        +BatchNorm2d bn2
        +ReLU relu2
        +MaxPool2d pool2
        +forward(x)
    }

    class Classify {
        +Flatten flatten
        +Linear fc1
        +Dropout dropout1
        +Linear fc2
        +Dropout dropout2
        +Linear output
        +forward(x)
    }

    CNN *-- Features : contains
    CNN *-- Classify : contains
```

## 4. Important PyTorch Components

### 4.1 `nn.Conv2d()`

Used to create a convolutional layer.

```
nn.Conv2d(
    in_channels=1,
    out_channels=32,
    kernel_size=3
)
```

- `in_channels`: Number of input channels.
    
- `out_channels`: Number of filters.
    
- `kernel_size`: Size of each filter.
    

### 4.2 `nn.MaxPool2d()`

Used to reduce the spatial dimensions of feature maps.

```
nn.MaxPool2d(kernel_size=2, stride=2)
```

### 4.3 `nn.Flatten()`

Converts multidimensional feature maps into a 1D feature vector for fully connected layers.

```
nn.Flatten()
```

### 4.4 `nn.BatchNorm2d()`

Batch Normalization normalizes activations across a mini-batch for each channel.

**Benefits:**

- Helps stabilize training.
    
- Can allow faster and more reliable optimization.
    
- Provides a mild regularization effect.
    

```
nn.BatchNorm2d(32)
```

Use `BatchNorm2d` for convolutional feature maps and `BatchNorm1d` for typical fully connected layer outputs.

### 4.5 `nn.Dropout()`

Dropout randomly disables a fraction of neurons during training.

**Benefits:**

- Helps prevent overfitting.
    
- Reduces dependency on particular neurons.
    
- Encourages the network to learn more robust features.
    

```
nn.Dropout(0.5)
```

Here, `0.5` means 50% of the activations are randomly set to zero during training.

> [!warning] Remember  
> Dropout is active during training and automatically disabled during evaluation using `model.eval()`.

## 5. Converting Image Data for CNN

In the previous ANN implementation, images were flattened into 1D vectors.

For CNNs, we need to preserve the 2D image structure.

```
# ANN input
x = x.view(-1, 784)

# CNN input
x = x.view(-1, 1, 28, 28)
```

|ANN|CNN|
|---|---|
|`(Batch Size, 784)`|`(Batch Size, 1, 28, 28)`|
|1D representation|2D image representation with channels|

> [!tip] Important  
> The CNN does not require manual feature extraction. Convolution filters learn useful image features during training.

## 6. PyTorch Implementation

The model is divided into two sequential containers:

- `Features`: Extracts features using convolution and pooling.
    
- `Classify`: Classifies the extracted features using fully connected layers.
    

### 6.1 Model Definition

```
import torch
import torch.nn as nn

class CNN(nn.Module):

    def __init__(self, num_classes=10):
        super().__init__()

        # Feature Extraction
        self.features = nn.Sequential(

            nn.Conv2d(1, 32, kernel_size=3),
            nn.BatchNorm2d(32),
            nn.ReLU(),
            nn.MaxPool2d(2, 2),

            nn.Conv2d(32, 64, kernel_size=3),
            nn.BatchNorm2d(64),
            nn.ReLU(),
            nn.MaxPool2d(2, 2)
        )

        # Classification
        self.classify = nn.Sequential(

            nn.Flatten(),

            nn.Linear(64 * 5 * 5, 128),
            nn.ReLU(),
            nn.Dropout(0.5),

            nn.Linear(128, 64),
            nn.ReLU(),
            nn.Dropout(0.5),

            nn.Linear(64, num_classes)
        )

    def forward(self, x):

        x = self.features(x)
        x = self.classify(x)

        return x
```

### 6.2 Model Initialization

```
model = CNN(num_classes=10)

print(model)
```

### 6.3 Loss Function and Optimizer

```
criterion = nn.CrossEntropyLoss()

optimizer = torch.optim.SGD(
    model.parameters(),
    lr=0.01
)
```

- `CrossEntropyLoss`: Used for multiclass classification.
    
- `SGD`: Updates model parameters using gradients.
    
- `lr`: Controls the learning rate.
    

> [!warning] Important  
> `CrossEntropyLoss` expects raw logits. Do not apply `Softmax` in the final layer when using this loss function.

### 6.4 Training Loop

```
epochs = 10

for epoch in range(epochs):

    model.train()

    total_loss = 0

    for images, labels in train_loader:

        # Forward pass
        outputs = model(images)

        # Calculate loss
        loss = criterion(outputs, labels)

        # Backpropagation
        optimizer.zero_grad()
        loss.backward()

        # Update weights
        optimizer.step()

        total_loss += loss.item()

    print(
        f"Epoch [{epoch+1}/{epochs}], "
        f"Loss: {total_loss / len(train_loader):.4f}"
    )
```

### 6.5 Model Evaluation

```
model.eval()

correct = 0
total = 0

with torch.no_grad():

    for images, labels in test_loader:

        outputs = model(images)

        _, predicted = torch.max(outputs, 1)

        total += labels.size(0)
        correct += (predicted == labels).sum().item()

accuracy = 100 * correct / total

print(f"Test Accuracy: {accuracy:.2f}%")
```

> [!info] Training vs Evaluation
> 
> - `model.train()` enables training behavior, including Dropout.
>     
> - `model.eval()` switches to evaluation behavior, disabling Dropout and using BatchNorm's running statistics.
>     
> - `torch.no_grad()` prevents gradient calculation during evaluation.
>     

### 6.6 CNN Training Sequence Diagram

This diagram shows how the model, loss function and optimizer interact during one training iteration.

```mermaid
sequenceDiagram
    participant D as DataLoader
    participant M as CNN Model
    participant L as Loss Function
    participant O as Optimizer

    D->>M: Send images and labels
    M->>M: Forward pass
    M-->>L: Predicted logits
    D-->>L: Actual labels
    L->>L: Calculate loss
    O->>M: zero_grad()
    L->>M: loss.backward()
    M-->>O: Computed gradients
    O->>M: optimizer.step()
    M-->>D: Updated model for next batch
```

### 6.7 Model Training States

```mermaid
stateDiagram-v2
    [*] --> Initialized
    Initialized --> Training
    Training --> ForwardPass
    ForwardPass --> LossCalculation
    LossCalculation --> Backpropagation
    Backpropagation --> WeightUpdate
    WeightUpdate --> Training: Next batch
    Training --> Evaluation: Training complete
    Evaluation --> [*]
```

## 7. Results: ANN vs CNN

The video compares the previous ANN model with the newly implemented CNN model.

|Model|Test Accuracy|
|---|---|
|ANN|~90%|
|CNN|~92.6%|

<mark>Improvement: Approximately 2.6 percentage points.</mark>

> [!success] Observation  
> CNN performs better because it preserves spatial information and automatically learns local image features through convolution layers.

## 8. Three Stages of CNN Development

The video describes the development process in three stages:

```mermaid
flowchart TD
    A["Stage 1: Basic CNN"] --> B["Build Convolution + Pooling Architecture"]
    B --> C["Stage 2: Optimization"]
    C --> D["Hyperparameter Tuning"]
    D --> E["Stage 3: Transfer Learning"]
    E --> F["Use Pretrained Models"]
```

|Stage|Objective|
|---|---|
|Basic CNN|Build and train a CNN from scratch|
|Optimization|Improve performance through hyperparameter tuning|
|Transfer Learning|Reuse pretrained models for image classification|

## 9. Key Terminology

|Term|Definition|
|---|---|
|CNN|Neural network designed primarily for grid-like data such as images|
|Convolution|Operation that extracts local features using filters|
|Kernel / Filter|Small matrix used to detect patterns|
|Feature Map|Output generated by a convolution operation|
|Pooling|Operation that reduces spatial dimensions|
|Max Pooling|Selects the maximum value from a local region|
|Flatten|Converts multidimensional data into a 1D vector|
|Batch Normalization|Normalizes layer activations during training|
|Dropout|Randomly disables neurons during training|
|Transfer Learning|Reuses knowledge from a pretrained model|

> [!summary] Core Understanding  
> A CNN first extracts meaningful features from an image using convolution and pooling layers. It then flattens those features and passes them through fully connected layers to perform classification.
> 
> In the Fashion MNIST experiment, the CNN achieved approximately **92.6% test accuracy**, improving upon the previous ANN result of approximately **90%**.