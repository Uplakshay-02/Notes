---

tags:

- PyTorch
    
- DeepLearning
    
- ANN
    
- Overfitting
    
- Regularization
    

---

# Reducing Overfitting in PyTorch

## 1. Problem Identification: Overfitting

**Overfitting** occurs when a neural network learns the training data too closely, including unnecessary patterns and noise, resulting in poor generalization to unseen data.

### Observed Model Performance

|Dataset|Accuracy|
|---|---|
|Training Data|98%|
|Testing Data|88%|
|Accuracy Gap|10%|

The model performs very well on training data but struggles to achieve similar performance on testing data.

**Reason:** The model has learned the training data too specifically instead of learning general patterns.

> [!danger] Overfitting  
> High training accuracy + Low testing accuracy = Poor Generalization.

### Overfitting Diagram

```mermaid
flowchart TD
    A["Training Dataset"] --> B["Neural Network"]
    B --> C["Learns Training Patterns"]
    C --> D["Overfitting"]
    D --> E["Training Accuracy: 98%"]
    D --> F["Testing Accuracy: 88%"]
    F --> G["Poor Generalization"]
```

## 2. Techniques to Reduce Overfitting

Several techniques can help reduce overfitting:

|Technique|Purpose|
|---|---|
|More Training Data|Helps the model learn diverse patterns.|
|Simplifying Architecture|Reduces model complexity.|
|Regularization|Penalizes overly complex model parameters.|
|Dropout|Randomly disables neurons during training.|
|Data Augmentation|Creates modified training samples.|
|Batch Normalization|Normalizes layer activations and adds a slight regularization effect.|
|Early Stopping|Stops training when validation performance stops improving.|

**Techniques implemented in the video:**

1. Dropout
    
2. Batch Normalization
    
3. L2 Regularization
    

---

## 3. Dropout

**Dropout** is a regularization technique that randomly deactivates a fraction of neurons during the training forward pass.

### Why Dropout?

Without dropout, neurons may become overly dependent on specific neurons or connections.

Dropout reduces this dependency by randomly disabling neurons during training.

**Working:**

- Randomly selects neurons to deactivate.
    
- Deactivated neurons do not participate in that training pass.
    
- Different neurons may be deactivated in different iterations.
    
- Helps prevent over-reliance on specific connections.
    

### Diagram

```mermaid
flowchart TD
    A["Input Layer"] --> B["Hidden Layer"]
    B --> C["Dropout"]
    C --> D["Active Neurons"]
    C --> E["Randomly Deactivated Neurons"]
    D --> F["Output Layer"]
```

### PyTorch Implementation

```
import torch.nn as nn

model = nn.Sequential(
    nn.Linear(784, 128),
    nn.ReLU(),
    nn.Dropout(0.5),

    nn.Linear(128, 64),
    nn.ReLU(),
    nn.Dropout(0.5),

    nn.Linear(64, 10)
)
```

**Important:**

- `nn.Dropout(0.5)` means 50% dropout probability.
    
- Dropout is active during training.
    
- Dropout is automatically disabled during evaluation using `model.eval()`.
    

> [!tip] Remember  
> Dropout → Randomly deactivates neurons → Reduces overfitting.

---

## 4. Batch Normalization

**Batch Normalization** is a technique that normalizes layer activations within a mini-batch to improve training stability.

### Why Batch Normalization?

During training, the distribution of activations can change as model parameters are updated.

Batch Normalization helps stabilize these activations and can also provide a slight regularization effect.

### Working

1. Calculates the mean of batch activations.
    
2. Calculates the variance of batch activations.
    
3. Normalizes the activations.
    
4. Applies learnable scale and shift parameters.
    

### Mathematical Formula

**Normalization:**

$$  
\hat{x} = \frac{x-\mu_B}{\sqrt{\sigma_B^2+\epsilon}}  
$$

**Scale and Shift:**

$$  
y = \gamma\hat{x}+\beta  
$$

Where:

|Symbol|Meaning|
|---|---|
|(x)|Input activation|
|(\mu_B)|Batch mean|
|(\sigma_B^2)|Batch variance|
|(\epsilon)|Small constant for numerical stability|
|(\gamma)|Learnable scaling parameter|
|(\beta)|Learnable shifting parameter|

### Diagram

```mermaid
flowchart TD
    A["Layer Activations"] --> B["Calculate Batch Mean"]
    A --> C["Calculate Batch Variance"]
    B --> D["Normalize Activations"]
    C --> D
    D --> E["Scale and Shift"]
    E --> F["Normalized Output"]
```

### PyTorch Implementation

```
import torch.nn as nn

model = nn.Sequential(
    nn.Linear(784, 128),
    nn.BatchNorm1d(128),
    nn.ReLU(),

    nn.Linear(128, 64),
    nn.BatchNorm1d(64),
    nn.ReLU(),

    nn.Linear(64, 10)
)
```

**Important:**

- `nn.BatchNorm1d()` is used for fully connected layers.
    
- `nn.BatchNorm2d()` is commonly used for convolutional feature maps.
    
- Batch Normalization maintains running statistics for evaluation.
    

> [!tip] Remember  
> Batch Normalization → Normalizes activations → Stabilizes training.

---

## 5. L2 Regularization

**L2 Regularization** is a technique that adds a penalty to the loss function based on the squared values of model weights.

### Why L2 Regularization?

Large weights can make a model overly sensitive to particular input features.

L2 Regularization discourages excessively large weights and encourages more distributed learning across features.

### Mathematical Formula

**Original Loss:**

$$  
L = L_{original}  
$$

**L2 Regularized Loss:**

$$  
L_{total} = L_{original}+\lambda\sum_{i=1}^{n}w_i^2  
$$

Where:

|Symbol|Meaning|
|---|---|
|(L_{original})|Original loss function|
|(L_{total})|Total regularized loss|
|(\lambda)|Regularization strength|
|(w_i)|Model weights|
|(n)|Total number of weights|

### Working

```mermaid
flowchart TD
    A["Model Predictions"] --> B["Original Loss"]
    C["Model Weights"] --> D["L2 Penalty"]
    D --> E["Squared Weight Penalty"]
    B --> F["Total Loss"]
    E --> F
    F --> G["Backward Pass"]
    G --> H["Optimizer Update"]
```

### PyTorch Implementation

L2 regularization can be implemented using `weight_decay` in the optimizer.

```
optimizer = torch.optim.SGD(
    model.parameters(),
    lr=0.01,
    weight_decay=0.001
)
```

**Important:**

- `weight_decay` controls the regularization strength.
    
- Higher values apply a stronger penalty.
    
- It discourages excessively large weights.
    

> [!tip] Remember  
> L2 Regularization → Penalizes large weights → Helps reduce overfitting.

---

## 6. Comparison of Three Techniques

|Technique|How It Works|Main Purpose|
|---|---|---|
|Dropout|Randomly deactivates neurons.|Prevents neuron dependency.|
|Batch Normalization|Normalizes layer activations.|Stabilizes training.|
|L2 Regularization|Penalizes squared weight values.|Prevents excessively large weights.|

### Combined Working

```mermaid
flowchart TD
    A["Neural Network"] --> B["Dropout"]
    B --> C["Batch Normalization"]
    C --> D["L2 Regularization"]
    D --> E["Training"]
    E --> F["Reduced Overfitting"]
    F --> G["Better Generalization"]
```

---

## 7. Evaluation and Results

After implementing Dropout, Batch Normalization and L2 Regularization, the model is retrained.

### Before vs After

|Metric|Before|After|
|---|---|---|
|Training Accuracy|98%|93.2%|
|Testing Accuracy|88%|88.3%|
|Accuracy Gap|10%|4.9%|

### Accuracy Gap Calculation

**Before Optimization:**

$$  
98-88=10%  
$$

**After Optimization:**

$$  
93.2-88.3=4.9%  
$$

The accuracy gap decreases from 10 to 4.9 percentage points.

### Results Visualization

```mermaid
flowchart TD
    A["Before Regularization"] --> B["Training: 98%"]
    A --> C["Testing: 88%"]
    B --> D["Gap: 10 Percentage Points"]
    C --> D

    E["After Regularization"] --> F["Training: 93.2%"]
    E --> G["Testing: 88.3%"]
    F --> H["Gap: 4.9 Percentage Points"]
    G --> H
```

> [!success] Result  
> Training accuracy decreased while testing accuracy remained stable. This indicates improved generalization and reduced overfitting.

---

## 8. Complete PyTorch Implementation

The following example combines all three techniques in the Fashion MNIST ANN model.

### Model Architecture

```
import torch
import torch.nn as nn
import torch.optim as optim

# ANN with Dropout and Batch Normalization
class MyNeuralNet(nn.Module):

    def __init__(self):
        super().__init__()

        self.model = nn.Sequential(
            nn.Flatten(),

            nn.Linear(784, 128),
            nn.BatchNorm1d(128),
            nn.ReLU(),
            nn.Dropout(0.5),

            nn.Linear(128, 64),
            nn.BatchNorm1d(64),
            nn.ReLU(),
            nn.Dropout(0.5),

            nn.Linear(64, 10)
        )

    def forward(self, x):
        return self.model(x)


# Initialize model
model = MyNeuralNet()

# Loss function
criterion = nn.CrossEntropyLoss()

# Optimizer with L2 Regularization
optimizer = optim.SGD(
    model.parameters(),
    lr=0.01,
    weight_decay=0.001
)
```

### Training Loop

```
epochs = 100

for epoch in range(epochs):

    model.train()

    for images, labels in train_loader:

        # Forward pass
        outputs = model(images)

        # Calculate loss
        loss = criterion(outputs, labels)

        # Clear gradients
        optimizer.zero_grad()

        # Backward pass
        loss.backward()

        # Update parameters
        optimizer.step()

    print(
        f"Epoch [{epoch+1}/{epochs}], "
        f"Loss: {loss.item():.4f}"
    )
```

### Evaluation Loop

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

> [!warning] Code Context  
> This is the model, training and evaluation implementation. It assumes `train_loader` and `test_loader` have already been created. The exact accuracy depends on the dataset, hyperparameters and training run.