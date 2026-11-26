
# PyTorch – Building a Neural Network from Scratch

## 1. Introduction & Objective

The objective is to build a **single-neuron neural network** for binary classification using the Breast Cancer dataset.

**Previous Concepts Covered:**

- PyTorch tensors and tensor operations.
    
- Computational graphs.
    
- Autograd and automatic differentiation.
    

**Implementation Approach:**

The training pipeline follows the standard PyTorch workflow, but some components are implemented manually to understand their internal working.

|Component|Implementation|
|---|---|
|Model|Manually defined|
|Forward Pass|Manually implemented|
|Loss Function|Manual Binary Cross-Entropy|
|Backward Pass|PyTorch Autograd|
|Parameter Update|Manual Gradient Descent|

## 2. Data Preprocessing

The Breast Cancer dataset is loaded using Pandas and prepared before feeding it into the neural network.

### Steps

1. **Loading Data:** Load the dataset using Pandas.
    
2. **Removing Irrelevant Columns:** Drop unnecessary columns such as ID.
    
3. **Train-Test Split:** Divide the dataset into training and testing sets.
    
4. **Feature Scaling:** Apply `StandardScaler` to normalize input features.
    
5. **Label Encoding:** Convert categorical target labels into binary values (0 and 1).
    
6. **Tensor Conversion:** Convert NumPy arrays into PyTorch tensors using `torch.from_numpy()`.
    

### Workflow

```mermaid
flowchart TD
    A["Breast Cancer Dataset"] --> B["Remove ID Column"]
    B --> C["Train-Test Split"]
    C --> D["Feature Scaling"]
    D --> E["Label Encoding"]
    E --> F["NumPy to PyTorch Tensors"]
    F --> G["Training & Testing Data"]
```

## 3. Neural Network Definition

A custom class named `MySimpleNeuralNetwork` is created to define a single-neuron neural network.

**Model Configuration:**

- Input features: 30
    
- Weights: Initialized randomly.
    
- Bias: Initialized to zero.
    
- Activation Function: Sigmoid.
    
- Output: Probability between 0 and 1.
    

### 3.1 Forward Pass

The forward pass calculates the weighted sum of inputs and applies the sigmoid activation function.

**Step 1: Linear Transformation**

$$  
z = WX + b  
$$

**Step 2: Sigmoid Activation**

$$  
\hat{y} = \frac{1}{1+e^{-z}}  
$$

Where:

- $X$ = Input features.
    
- $W$ = Weights.
    
- $b$ = Bias.
    
- $\hat{y}$ = Predicted probability.
    

## 4. Loss Function – Binary Cross-Entropy

Binary Cross-Entropy (BCE) measures the difference between predicted probabilities and actual binary labels.

**Formula:**

$$  
L = -\frac{1}{N}\sum_{i=1}^{N}  
[y_i\log(\hat{y}_i)  
+(1-y_i)\log(1-\hat{y}_i)]  
$$

Where:

- $N$ = Number of samples.
    
- $y_i$ = Actual label.
    
- $\hat{y}_i$ = Predicted probability.
    

**Objective:** Minimize the loss to improve model predictions.

## 5. Backward Pass – Autograd

PyTorch Autograd automatically calculates gradients using the computational graph.

```
loss.backward()
```

It calculates gradients with respect to the model parameters:

$$  
\frac{\partial L}{\partial W}  
\quad,\quad  
\frac{\partial L}{\partial b}  
$$

These gradients are used to update weights and bias.

## 6. Parameter Update – Gradient Descent

The weights and bias are updated manually using gradient descent.

**Update Equations:**

$$  
W = W - \eta \frac{\partial L}{\partial W}  
$$

$$  
b = b - \eta \frac{\partial L}{\partial b}  
$$

Where $\eta$ represents the learning rate.

### Why `torch.no_grad()`?

Parameter updates should not be tracked by Autograd because they are optimization operations, not part of the computational graph for the next forward pass.

```
with torch.no_grad():
    weights -= learning_rate * weights.grad
    bias -= learning_rate * bias.grad
```

### Gradient Reset

PyTorch accumulates gradients by default during backward passes.

Therefore, gradients must be cleared before the next training iteration.

```
weights.grad.zero_()
bias.grad.zero_()
```

## 7. Complete Training Pipeline

The training process repeats the forward pass, loss calculation, backward pass and parameter update for every epoch.

```mermaid
flowchart TD
    A["Input Training Data"] --> B["Forward Pass"]
    B --> C["Calculate Predictions"]
    C --> D["Calculate BCE Loss"]
    D --> E["loss.backward()"]
    E --> F["Calculate Gradients"]
    F --> G["Update Weights & Bias"]
    G --> H["Clear Gradients"]
    H --> I["Next Epoch"]
    I --> B
```

## 8. Model Evaluation

After training, the model is evaluated using the test dataset.

### Steps

1. Pass test data through the trained model.
    
2. Generate predicted probabilities using the sigmoid function.
    
3. Convert probabilities into binary classes using a threshold of 0.5.
    
4. Compare predictions with actual labels.
    
5. Calculate accuracy.
    

**Classification Rule:**

$$  
\hat{y}_{class} =  
\begin{cases}  
1 & \text{if } \hat{y} \geq 0.5 \  
0 & \text{if } \hat{y} < 0.5  
\end{cases}  
$$

**Accuracy Formula:**

$$  
Accuracy = \frac{Correct\ Predictions}{Total\ Predictions}  
\times 100  
$$

## 9. Complete Neural Network Workflow

```mermaid
flowchart TD
    A["Dataset"] --> B["Data Preprocessing"]
    B --> C["Convert to PyTorch Tensors"]
    C --> D["Initialize Weights & Bias"]
    D --> E["Forward Pass"]
    E --> F["Calculate BCE Loss"]
    F --> G["Backward Pass: Autograd"]
    G --> H["Manual Gradient Descent"]
    H --> I["Reset Gradients"]
    I --> J{"Training Complete?"}
    J -->|No| E
    J -->|Yes| K["Model Evaluation"]
    K --> L["Calculate Accuracy"]
```

## 10. PyTorch Modules Introduced Next

The instructor explains that manually implemented components will be replaced with built-in PyTorch modules.

|Manual Implementation|PyTorch Module|
|---|---|
|Manual model definition|`torch.nn`|
|Manual loss calculation|Built-in loss functions (`torch.nn`)|
|Manual gradient descent|`torch.optim`|

**Examples of Optimizers:**

- SGD (Stochastic Gradient Descent)
    
- Adam
    
- RMSprop
    

These modules simplify model development and provide implementations of commonly used neural network components and optimization algorithms.



## 11. Complete Runnable PyTorch Code

> [!note] Dataset  
> This implementation uses Scikit-learn's built-in Breast Cancer Wisconsin dataset. Its 30 numerical features are used as input, and the two diagnosis classes are encoded as 0 and 1.

### Step 1: Import Libraries and Load Dataset

```python
import torch
import torch.nn as nn
import pandas as pd
import numpy as np

from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, LabelEncoder
```

```python
# Load dataset
data = load_breast_cancer()

# Create DataFrame
df = pd.DataFrame(data.data, columns=data.feature_names)

# Remove unnecessary columns if present
df = df.drop(columns=["ID"], errors="ignore")

# Encode target labels
encoder = LabelEncoder()
y = encoder.fit_transform(data.target_names[data.target])

# Features
X = df.values

print("Dataset Shape:", X.shape)
print("Target Classes:", encoder.classes_)
```

### Step 2: Split and Scale Data

```python
# Train-test split
X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

# Feature scaling
scaler = StandardScaler()

X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)

print("Training Shape:", X_train.shape)
print("Testing Shape:", X_test.shape)
```

### Step 3: Convert Data into PyTorch Tensors

```python
# Convert NumPy arrays into PyTorch tensors
X_train = torch.from_numpy(X_train).float()
X_test = torch.from_numpy(X_test).float()

y_train = torch.from_numpy(y_train).float().reshape(-1, 1)
y_test = torch.from_numpy(y_test).float().reshape(-1, 1)

print("X_train:", X_train.shape)
print("y_train:", y_train.shape)
```

### Step 4: Define Neural Network

Create a custom class with randomly initialized weights and zero-initialized bias.

```python
class MySimpleNeuralNetwork:

    def __init__(self, num_features):

        self.weights = torch.randn(
            num_features, 1, requires_grad=True
        )

        self.bias = torch.zeros(
            1, requires_grad=True
        )

    def forward(self, X):

        z = torch.matmul(X, self.weights) + self.bias

        y_pred = torch.sigmoid(z)

        return y_pred
```

### Step 5: Define Binary Cross-Entropy Loss

```python
def binary_cross_entropy(y_pred, y_true):

    epsilon = 1e-7

    y_pred = torch.clamp(
        y_pred, epsilon, 1 - epsilon
    )

    loss = -torch.mean(
        y_true * torch.log(y_pred)
        + (1 - y_true) * torch.log(1 - y_pred)
    )

    return loss
```

### Step 6: Initialize Model and Hyperparameters

```python
# Initialize model
model = MySimpleNeuralNetwork(
    num_features=X_train.shape[1]
)

# Hyperparameters
learning_rate = 0.01
epochs = 100
```

### Step 7: Train the Neural Network

This is the main training loop containing all four training steps.

```python
for epoch in range(epochs):

    # 1. Forward Pass
    y_pred = model.forward(X_train)

    # 2. Loss Calculation
    loss = binary_cross_entropy(y_pred, y_train)

    # 3. Backward Pass
    loss.backward()

    # 4. Parameter Update
    with torch.no_grad():

        model.weights -= (
            learning_rate * model.weights.grad
        )

        model.bias -= (
            learning_rate * model.bias.grad
        )

    # 5. Reset Gradients
    model.weights.grad.zero_()
    model.bias.grad.zero_()

    if (epoch + 1) % 10 == 0:
        print(
            f"Epoch [{epoch+1}/{epochs}], "
            f"Loss: {loss.item():.4f}"
        )
```

### Step 8: Evaluate the Model

```python
with torch.no_grad():

    # Forward pass on test data
    y_pred = model.forward(X_test)

    # Convert probabilities into classes
    y_pred_class = (y_pred >= 0.5).float()

    # Calculate accuracy
    accuracy = (
        (y_pred_class == y_test).float().mean()
    )

print("Test Accuracy:", accuracy.item() * 100, "%")
```

