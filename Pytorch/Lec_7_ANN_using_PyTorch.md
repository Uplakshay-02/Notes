
---
# Building an Artificial Neural Network (ANN) using PyTorch

## 1. Introduction to ANN

An **Artificial Neural Network (ANN)** is a deep learning model inspired by the structure and functioning of the human brain.

It consists of interconnected neurons organized into different layers that learn patterns from data.

**Also Known As:** Multi-Layer Perceptron (MLP).

**Objective:** Build an end-to-end ANN classification model using PyTorch.

### Basic Architecture

An ANN consists of three main types of layers:

1. **Input Layer:** Receives input features.
    
2. **Hidden Layers:** Learn complex patterns using weights, biases and activation functions.
    
3. **Output Layer:** Produces predictions.
    

```mermaid
flowchart TD
    A["Input Layer<br/>784 Neurons"] --> B["Hidden Layer 1<br/>128 Neurons + ReLU"]
    B --> C["Hidden Layer 2<br/>64 Neurons + ReLU"]
    C --> D["Output Layer<br/>10 Neurons"]
    D --> E["Predicted Class"]
```

> [!info] Core Concept  
> ANN learns by adjusting weights and biases to minimize the difference between predicted and actual outputs.

---

## 2. Dataset: Fashion MNIST

**Fashion MNIST** is a dataset containing grayscale images of clothing and accessories. It is commonly used for image classification tasks.

### Dataset Characteristics

|Property|Description|
|---|---|
|Total Images|70,000|
|Image Size|28 × 28 pixels|
|Image Type|Grayscale|
|Number of Classes|10|
|Pixel Range|0–255|
|Task|Image Classification|

**Examples of Classes:**

- T-shirt / Top
    
- Trouser
    
- Pullover
    
- Dress
    
- Coat
    
- Sandal
    
- Shirt
    
- Sneaker
    
- Bag
    
- Ankle Boot
    

### Dataset Images

Each image contains 28 × 28 pixels.

<text-placeholder />

### Dataset Structure

```mermaid
flowchart TD
    A["Fashion MNIST Dataset<br/>70,000 Images"] --> B["Training Dataset"]
    A --> C["Testing Dataset"]
    B --> D["Training Images"]
    C --> E["Testing Images"]
    D --> F["ANN Classification"]
    E --> G["Model Evaluation"]
```

> [!note] Video Implementation  
> Instead of using the complete dataset, the instructor selects a subset of **6,000 images** to reduce training time because the tutorial uses CPU training.

---

## 3. Data Preprocessing

Before training an ANN, the dataset must be prepared in a suitable format.

### 3.1 Subset Selection

- Full dataset contains approximately 70,000 images.
    
- The tutorial uses 6,000 images.
    
- This reduces computational requirements and training time.
    

### 3.2 Pixel Normalization

Original pixel values range from 0 to 255.

To normalize them into the range 0 to 1, divide each pixel value by 255.

**Formula:**

$$  
X_{normalized} = \frac{X}{255}  
$$

**Example:**

$$  
\frac{128}{255} \approx 0.502  
$$

**Why Normalization?**

- Keeps input values within a smaller range.
    
- Helps improve training stability.
    
- Makes optimization easier.
    

### 3.3 Custom Dataset Class

PyTorch provides the `Dataset` class to manage data and access individual samples.

Three essential methods:

|Method|Purpose|
|---|---|
|`__init__()`|Initializes and stores dataset information.|
|`__len__()`|Returns the total number of samples.|
|`__getitem__()`|Returns a specific sample using its index.|

**Import:**

```
from torch.utils.data import Dataset
```

### 3.4 DataLoader

`DataLoader` divides the dataset into mini-batches and provides them to the training loop.

```
from torch.utils.data import DataLoader

train_loader = DataLoader(
    train_dataset,
    batch_size=32,
    shuffle=True
)

test_loader = DataLoader(
    test_dataset,
    batch_size=32,
    shuffle=False
)
```

**Important:**

- `shuffle=True` → Randomizes training samples.
    
- `shuffle=False` → Maintains the testing sample order.
    

### Preprocessing Workflow

```mermaid
flowchart TD
    A["Fashion MNIST Images"] --> B["Select 6,000 Images"]
    B --> C["Normalize Pixel Values"]
    C --> D["Create Custom Dataset"]
    D --> E["Create DataLoader"]
    E --> F["Mini-Batches"]
    F --> G["ANN Model"]
```

---

## 4. ANN Architecture

The instructor builds a neural network using the `nn.Sequential` container.

### Network Architecture

|Layer|Neurons|Activation|
|---|---|---|
|Input Layer|784|None|
|Hidden Layer 1|128|ReLU|
|Hidden Layer 2|64|ReLU|
|Output Layer|10|None|

### Why 784 Input Neurons?

Each image has dimensions of 28 × 28.

$$  
28 \times 28 = 784  
$$

Therefore, each image is flattened into a vector containing 784 features.

### Why 10 Output Neurons?

Fashion MNIST contains 10 different classes. Therefore, the output layer contains 10 neurons, one for each class.

### Architecture Diagram

```mermaid
flowchart TD
    A["Input Image<br/>28 × 28"] --> B["Flatten<br/>784 Features"]
    B --> C["Linear Layer<br/>784 → 128"]
    C --> D["ReLU Activation"]
    D --> E["Linear Layer<br/>128 → 64"]
    E --> F["ReLU Activation"]
    F --> G["Output Layer<br/>64 → 10"]
    G --> H["10 Class Scores"]
```

### Model Implementation

```
import torch.nn as nn

class MyNeuralNet(nn.Module):

    def __init__(self):
        super().__init__()

        self.model = nn.Sequential(
            nn.Flatten(),
            nn.Linear(784, 128),
            nn.ReLU(),
            nn.Linear(128, 64),
            nn.ReLU(),
            nn.Linear(64, 10)
        )

    def forward(self, x):
        return self.model(x)
```

> [!tip] Understanding nn.Sequential  
> `nn.Sequential` stacks multiple layers in order. The output of one layer automatically becomes the input of the next layer.

---

## 5. Model Training

The model is trained using:

|Component|Description|
|---|---|
|Epochs|100|
|Optimizer|Stochastic Gradient Descent (SGD)|
|Loss Function|CrossEntropyLoss|
|Architecture|ANN / MLP|
|Framework|PyTorch|

### 5.1 Loss Function

**CrossEntropyLoss** measures the difference between predicted class scores and actual class labels.

```
criterion = nn.CrossEntropyLoss()
```

### 5.2 Optimizer

**Stochastic Gradient Descent (SGD)** updates model weights and biases to minimize the loss.

```
optimizer = torch.optim.SGD(
    model.parameters(),
    lr=0.01
)
```

### 5.3 Training Pipeline

Every training batch follows four main steps:

1. **Forward Pass:** Generate predictions using input data.
    
2. **Loss Calculation:** Calculate prediction error.
    
3. **Backward Pass:** Calculate gradients using backpropagation.
    
4. **Parameter Update:** Update weights and biases using the optimizer.
    

### Training Workflow

```mermaid
flowchart TD
    A["Training DataLoader"] --> B["Get Mini-Batch"]
    B --> C["Forward Pass"]
    C --> D["Predictions"]
    D --> E["Calculate Loss"]
    E --> F["Backward Pass"]
    F --> G["Calculate Gradients"]
    G --> H["Optimizer Step"]
    H --> I{"More Batches?"}
    I -->|Yes| B
    I -->|No| J["Next Epoch"]
    J --> K{"100 Epochs Completed?"}
    K -->|No| B
    K -->|Yes| L["Trained Model"]
```

---

## 6. Model Evaluation

After training, the model is evaluated using the testing dataset.

### 6.1 Evaluation Mode

```
model.eval()
```

`model.eval()` switches the model into evaluation mode.

It changes the behavior of certain layers such as Dropout and Batch Normalization.

### 6.2 Disable Gradient Calculation

```
with torch.no_grad():
    predictions = model(images)
```

`torch.no_grad()` disables gradient tracking during evaluation, reducing memory usage.

### 6.3 Prediction using torch.max()

The model produces 10 class scores for each image.

`torch.max()` identifies the class with the highest score.

```
_, predicted = torch.max(outputs, 1)
```

- `outputs` → Model's class scores.
    
- `1` → Dimension along which the maximum is calculated.
    
- `predicted` → Predicted class indices.
    

### 6.4 Accuracy Calculation

Accuracy measures the percentage of correctly classified images.

**Formula:**

$$  
Accuracy = \frac{\text{Correct Predictions}}{\text{Total Predictions}} \times 100  
$$

**Video Result:**

$$  
Accuracy \approx 83.2%  
$$

### Evaluation Workflow

```mermaid
flowchart TD
    A["Testing DataLoader"] --> B["Load Test Batch"]
    B --> C["model.eval()"]
    C --> D["torch.no_grad()"]
    D --> E["Forward Pass"]
    E --> F["torch.max()"]
    F --> G["Predicted Classes"]
    G --> H["Compare with Actual Labels"]
    H --> I["Calculate Accuracy"]
    I --> J["Final Accuracy ≈ 83.2%"]
```

---

## 7. Complete ANN Training Pipeline

The complete process combines preprocessing, model construction, training and evaluation.

```mermaid
flowchart TD
    A["Fashion MNIST Dataset"] --> B["Data Preprocessing"]
    B --> C["Normalization"]
    C --> D["Custom Dataset"]
    D --> E["DataLoader"]
    E --> F["ANN Model"]
    F --> G["Forward Pass"]
    G --> H["CrossEntropyLoss"]
    H --> I["Backward Pass"]
    I --> J["SGD Optimizer"]
    J --> K["Trained Model"]
    K --> L["Model Evaluation"]
    L --> M["Accuracy ≈ 83.2%"]
```

---

## 8. Complete Code Structure

The following code represents the main model training and evaluation workflow. It assumes the Fashion MNIST dataset has already been downloaded, preprocessed and converted into compatible tensors.

### Model, Training and Evaluation

```
import torch
import torch.nn as nn
import torch.optim as optim

# Model Architecture
class MyNeuralNet(nn.Module):

    def __init__(self):
        super().__init__()

        self.model = nn.Sequential(
            nn.Flatten(),
            nn.Linear(784, 128),
            nn.ReLU(),
            nn.Linear(128, 64),
            nn.ReLU(),
            nn.Linear(64, 10)
        )

    def forward(self, x):
        return self.model(x)


# Initialize Model
model = MyNeuralNet()

# Loss and Optimizer
criterion = nn.CrossEntropyLoss()
optimizer = optim.SGD(
    model.parameters(),
    lr=0.01
)


# Training Loop
for epoch in range(100):

    model.train()
    total_loss = 0

    for images, labels in train_loader:

        # Forward Pass
        outputs = model(images)

        # Loss Calculation
        loss = criterion(outputs, labels)

        # Backward Pass
        optimizer.zero_grad()
        loss.backward()

        # Parameter Update
        optimizer.step()

        total_loss += loss.item()

    print(
        f"Epoch {epoch+1}, "
        f"Loss: {total_loss / len(train_loader):.4f}"
    )


# Model Evaluation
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

> [!warning] Code Note  
> This is the model, training and evaluation portion, not a standalone script. It requires `train_loader` and `test_loader` to be created beforehand. The exact 83.2% result is the video's reported result, not a guaranteed output from this code.

---

## 9. Future Model Improvements

The instructor discusses several ways to improve model performance.

|Improvement|Purpose|
|---|---|
|Full Dataset|Train using all 70,000 images.|
|GPU Training|Accelerate computation on larger datasets.|
|Adam Optimizer|Experiment with adaptive learning rates.|
|RMSProp Optimizer|Experiment with adaptive optimization.|
|Learning Rate Tuning|Improve optimization behavior.|
|Hyperparameter Tuning|Find better model configurations.|
|Epoch Tuning|Experiment with training duration.|
|Dropout|Reduce overfitting.|
|Batch Normalization|Normalize intermediate activations and improve training behavior.|

### Overall Improvement Process

```mermaid
flowchart TD
    A["Basic ANN Model"] --> B["Experiment with Full Dataset"]
    B --> C["Try Different Optimizers"]
    C --> D["Tune Learning Rate"]
    D --> E["Tune Hyperparameters"]
    E --> F["Apply Dropout"]
    F --> G["Apply Batch Normalization"]
    G --> H["Evaluate Improved Model"]
```

---

## 10. Important PyTorch Components Used

|Component|Purpose|
|---|---|
|`nn.Module`|Base class for neural network models.|
|`nn.Sequential`|Stacks layers in sequence.|
|`nn.Flatten()`|Converts multidimensional input into a feature vector.|
|`nn.Linear()`|Performs a linear transformation.|
|`nn.ReLU()`|Introduces non-linearity.|
|`nn.CrossEntropyLoss()`|Calculates classification loss.|
|`torch.optim.SGD()`|Optimizes model parameters.|
|`model.train()`|Enables training mode.|
|`model.eval()`|Enables evaluation mode.|
|`torch.no_grad()`|Disables gradient tracking.|
|`torch.max()`|Finds maximum scores and predicted classes.|