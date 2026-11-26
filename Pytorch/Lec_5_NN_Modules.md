---
type: lecture-notes
course: PyTorch
topic: nn Module and Optimizers
tags:
  - pytorch
  - deep-learning
  - neural-networks
  - optimization
---

# PyTorch – Building Neural Networks Using nn and optim

> [!abstract] Overview  
> This lecture focuses on replacing manually implemented neural network components with PyTorch's built-in `torch.nn` and `torch.optim` modules to create cleaner and more efficient training pipelines.

## 🟢 1. Introduction

In the previous lecture, we built a neural network manually by implementing:

- Weight and bias initialization.
    
- Forward pass.
    
- Loss calculation.
    
- Gradient descent.
    
- Gradient resetting.
    

In this lecture, these manual operations are replaced with built-in PyTorch modules.

### Key Improvements

|Manual Implementation|Built-in PyTorch|
|---|---|
|Manual weight and bias initialization|`torch.nn`|
|Manual loss calculation|`nn` loss functions|
|Manual activation function|`nn.Sigmoid`, `nn.ReLU`|
|Manual gradient descent|`torch.optim`|
|Manual parameter updates|`optimizer.step()`|
|Manual gradient resetting|`optimizer.zero_grad()`|

> [!tip] Core Idea  
> PyTorch provides reusable components that eliminate the need to implement every operation manually.

## 🔵 2. torch.nn Module

`torch.nn` provides predefined classes and components for building neural networks.

### 2.1 nn.Module

`nn.Module` is the base class used to create custom neural network models in PyTorch.


```mermaid
mindmap
  root((Key Components of torch.nn))
    Modules (Layers)
      nn.Module
        Base class for all neural network modules
        Custom models and layers inherit this class
      Common Layers
        nn.Linear
          Fully Connected Layer
        nn.Conv2d
          Convolutional Layer
        nn.LSTM
          Recurrent Layer
    Activation Functions
      nn.ReLU
      nn.Sigmoid
      nn.Tanh
      Introduce non-linearity
      Learn complex patterns
    Loss Functions
      nn.CrossEntropyLoss
      nn.MSELoss
      nn.NLLLoss
      Measure prediction error
    Container Modules
      nn.Sequential
        Stack layers in sequence
    Regularization and Dropout
      nn.Dropout
      nn.BatchNorm2d
      Prevent overfitting
      Improve generalization
```

**Main Components:**

| Component      | Purpose                                           |
| -------------- | ------------------------------------------------- |
| `__init__()`   | Defines and initializes network layers.           |
| `forward()`    | Defines how input data flows through the network. |
| `nn.Linear()`  | Performs linear transformation.                   |
| `nn.Sigmoid()` | Applies sigmoid activation.                       |
| `nn.ReLU()`    | Applies ReLU activation.                          |

### Basic Structure

```
import torch
import torch.nn as nn

class MyNeuralNetwork(nn.Module):

    def __init__(self):
        super().__init__()

        self.linear = nn.Linear(30, 1)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):

        x = self.linear(x)
        x = self.sigmoid(x)

        return x
```

> [!info] Explanation
> 
> - `nn.Module` → Base class for neural networks.
>     
> - `super().__init__()` → Initializes the parent class.
>     
> - `nn.Linear(30, 1)` → Creates a layer with 30 input features and 1 output.
>     
> - `nn.Sigmoid()` → Converts output into a probability between 0 and 1.
>     
> - `forward()` → Defines the forward propagation process.
>     

### 2.2 nn.Linear()

`nn.Linear()` performs a linear transformation on the input data.

**Formula:**

$$  
y = xW^T + b  
$$

**Where:**

- $x$ = Input.
    
- $W$ = Weight matrix.
    
- $b$ = Bias.
    
- $y$ = Output.
    

**Syntax:**

```
nn.Linear(in_features, out_features)
```

**Example:**

```
nn.Linear(30, 1)
```

It creates a layer with 30 input features and 1 output neuron.

### 2.3 Built-in Activation Functions

PyTorch provides predefined activation functions through `torch.nn`.

|Activation|PyTorch Class|Purpose|
|---|---|---|
|Sigmoid|`nn.Sigmoid()`|Converts output into probability (0 to 1).|
|ReLU|`nn.ReLU()`|Converts negative values to zero.|

**Sigmoid:**

$$  
f(x) = \frac{1}{1+e^{-x}}  
$$

**ReLU:**

$$  
f(x) = \max(0,x)  
$$

> [!example] PyTorch Implementation
> 
> ```
> sigmoid = nn.Sigmoid()
> relu = nn.ReLU()
> ```

## 🟣 3. nn.Sequential()

`nn.Sequential()` is a container that allows multiple neural network layers to be arranged in sequence.

It automatically passes the output of one layer as the input to the next layer.

### Without Sequential

```
class MyNeuralNetwork(nn.Module):

    def __init__(self):
        super().__init__()

        self.linear = nn.Linear(30, 1)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):

        x = self.linear(x)
        x = self.sigmoid(x)

        return x
```

### With Sequential

```
model = nn.Sequential(
    nn.Linear(30, 1),
    nn.Sigmoid()
)
```

**Advantages:**

- Reduces boilerplate code.
    
- Automatically manages layer connections.
    
- Makes simple network architectures easier to define.
    

### Working

```mermaid
flowchart TD
    A["Input Data"] --> B["nn.Linear"]
    B --> C["nn.Sigmoid"]
    C --> D["Output"]

    style A fill:#dbeafe,stroke:#2563eb,color:#1e3a8a
    style B fill:#dcfce7,stroke:#16a34a,color:#14532d
    style C fill:#fef3c7,stroke:#d97706,color:#78350f
    style D fill:#f3e8ff,stroke:#9333ea,color:#581c87
```

> [!tip] Remember  
> `nn.Sequential()` is useful when layers follow a simple sequential structure.

## 🟡 4. Built-in Loss Functions

PyTorch provides predefined loss functions through `torch.nn`.

Instead of manually calculating loss, we can directly use these functions.

|Loss Function|PyTorch Class|Application|
|---|---|---|
|Binary Cross-Entropy|`nn.BCELoss()`|Binary classification|
|Cross-Entropy|`nn.CrossEntropyLoss()`|Multi-class classification|
|Mean Squared Error|`nn.MSELoss()`|Regression|

### Example: Binary Cross-Entropy

```
criterion = nn.BCELoss()

loss = criterion(y_pred, y_train)
```

**Explanation:**

- `criterion` → Loss function object.
    
- `y_pred` → Predicted probabilities.
    
- `y_train` → Actual labels.
    
- `loss` → Calculated error.
    

> [!important] Remember  
> `nn.BCELoss()` calculates Binary Cross-Entropy loss using predicted probabilities and actual binary labels.

## 🟠 5. torch.optim Module

`torch.optim` provides optimization algorithms to update neural network parameters using calculated gradients.

It eliminates the need to manually implement gradient descent.

### 5.1 Optimizers

|Optimizer|Description|
|---|---|
|SGD|Updates parameters using stochastic gradient descent.|
|Adam|Adaptive optimizer using estimates of first and second moments of gradients.|
|RMSprop|Uses moving averages of squared gradients for adaptive updates.|

### 5.2 model.parameters()

`model.parameters()` returns an iterator over the model's trainable parameters, including weights and biases.

```
model.parameters()
```

These parameters are passed to the optimizer so it knows which values to update.

### 5.3 Initializing Optimizer

```
optimizer = torch.optim.SGD(
    model.parameters(),
    lr=0.01
)
```

**Where:**

- `model.parameters()` → Trainable model parameters.
    
- `lr` → Learning rate.
    
- `SGD` → Stochastic Gradient Descent optimizer.
    

### 5.4 optimizer.step()

Updates model parameters using the gradients calculated during the backward pass.

```
optimizer.step()
```

### 5.5 optimizer.zero_grad()

Clears previously calculated gradients.

```
optimizer.zero_grad()
```

> [!warning] Why Zero Gradients?  
> PyTorch accumulates gradients by default, so they must be cleared before the next backward pass.

## 🔴 6. Optimized Training Pipeline

Using `torch.nn` and `torch.optim`, the training process becomes simpler.

### Training Steps

1. **Zero Gradients:** Clear previous gradients using `optimizer.zero_grad()`.
    
2. **Forward Pass:** Generate predictions using the model.
    
3. **Loss Calculation:** Calculate the loss using the built-in loss function.
    
4. **Backward Pass:** Calculate gradients using `loss.backward()`.
    
5. **Optimization Step:** Update model parameters using `optimizer.step()`.
    

### Complete Training Loop

```
# Training loop

for epoch in range(epochs):

    # 1. Clear previous gradients
    optimizer.zero_grad()

    # 2. Forward pass
    y_pred = model(X_train)

    # 3. Calculate loss
    loss = criterion(y_pred, y_train)

    # 4. Backward pass
    loss.backward()

    # 5. Update parameters
    optimizer.step()

    if (epoch + 1) % 10 == 0:
        print(f"Epoch: {epoch+1}, Loss: {loss.item():.4f}")
```

### Training Workflow

```mermaid
flowchart TD
    A["Training Data"] --> B["optimizer.zero_grad()"]
    B --> C["Forward Pass"]
    C --> D["Loss Calculation"]
    D --> E["loss.backward()"]
    E --> F["optimizer.step()"]
    F --> G["Next Epoch"]
    G --> B

    style A fill:#dbeafe,stroke:#2563eb,color:#1e3a8a
    style B fill:#fef3c7,stroke:#d97706,color:#78350f
    style C fill:#dcfce7,stroke:#16a34a,color:#14532d
    style D fill:#fce7f3,stroke:#db2777,color:#831843
    style E fill:#f3e8ff,stroke:#9333ea,color:#581c87
    style F fill:#ccfbf1,stroke:#0d9488,color:#134e4a
    style G fill:#e5e7eb,stroke:#4b5563,color:#1f2937
```

## 🔵 7. Manual vs Built-in PyTorch Implementation

|Operation|Manual Approach|Built-in Approach|
|---|---|---|
|Model definition|Custom weights and biases|`nn.Module`|
|Linear transformation|`torch.matmul()`|`nn.Linear()`|
|Activation|`torch.sigmoid()`|`nn.Sigmoid()`|
|Loss calculation|Manual BCE formula|`nn.BCELoss()`|
|Gradient calculation|Manual derivatives|`loss.backward()`|
|Parameter update|Manual gradient descent|`optimizer.step()`|
|Gradient reset|`.grad.zero_()`|`optimizer.zero_grad()`|

> [!success] Core Difference  
> **Manual approach** → We implement the underlying operations ourselves.
> 
> **Built-in approach** → PyTorch provides reusable components to handle these operations.

## 🟢 8. Complete PyTorch Training Architecture

```mermaid
flowchart TD
    A["Input Data"] --> B["Neural Network: nn.Module"]
    B --> C["Forward Pass"]
    C --> D["Predictions"]
    D --> E["Loss Function: nn"]
    E --> F["Backward Pass: Autograd"]
    F --> G["Gradients"]
    G --> H["Optimizer: torch.optim"]
    H --> I["Updated Parameters"]
    I --> J["Next Training Epoch"]
    J --> C

    style A fill:#dbeafe,stroke:#2563eb,color:#1e3a8a
    style B fill:#dcfce7,stroke:#16a34a,color:#14532d
    style C fill:#fef3c7,stroke:#d97706,color:#78350f
    style D fill:#fce7f3,stroke:#db2777,color:#831843
    style E fill:#f3e8ff,stroke:#9333ea,color:#581c87
    style F fill:#ffedd5,stroke:#ea580c,color:#7c2d12
    style G fill:#ccfbf1,stroke:#0d9488,color:#134e4a
    style H fill:#e0e7ff,stroke:#4f46e5,color:#312e81
    style I fill:#dcfce7,stroke:#16a34a,color:#14532d
    style J fill:#e5e7eb,stroke:#4b5563,color:#1f2937
```

> [!info] Important Distinction  
> `nn.Sequential()` is useful for straightforward layer-by-layer architectures. For models requiring custom operations, branching or multiple inputs, defining your own `nn.Module` with `forward()` is more flexible.