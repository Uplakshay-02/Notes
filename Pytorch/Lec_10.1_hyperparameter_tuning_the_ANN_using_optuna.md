---

title: "Hyperparameter Tuning using Optuna"  
subject: "Deep Learning"  
topic: "Artificial Neural Networks"  
tags:

- Deep-Learning
    
- PyTorch
    
- ANN
    
- Hyperparameter-Tuning
    
- Optuna
    
- Experiment-Tracking
    

---

# Hyperparameter Tuning using Optuna

> [!abstract] Core Concept  
> **Hyperparameter Tuning** is the process of systematically finding the best configuration of hyperparameters that produces the highest model performance.
> 
> Instead of manually selecting the number of layers, neurons, learning rate, batch size, etc., we use optimization libraries like **Optuna** to automate experimentation and find better configurations.

---

## 1. Why Hyperparameter Tuning?

While building an Artificial Neural Network (ANN), we make several decisions:

- How many hidden layers should the network have?
    
- How many neurons should each layer contain?
    
- Which optimizer should we use?
    
- What should the learning rate be?
    
- How many epochs should we train?
    
- What batch size should we select?
    

Initially, these values are often selected using intuition or trial and error.

However, manually testing every combination is inefficient.

**Example:**

Suppose we want to build an ANN for Fashion MNIST classification.

| Hyperparameter | Configuration A | Configuration B |
| -------------- | --------------- | --------------- |
| Hidden layers  | 2               | 3               |
| Neurons        | 128, 64         | 256, 128, 64    |
| Learning rate  | 0.01            | 0.001           |
| Batch size     | 64              | 128             |
| Optimizer      | SGD             | Adam            |

Both configurations may produce different accuracy.

The challenge is identifying which configuration performs best.

> [!important] Main Idea  
> We should not depend entirely on intuition. We should use systematic experimentation to identify the best hyperparameter configuration.

## 2. What are Hyperparameters?

Hyperparameters are configuration values that are set before or during the training process rather than learned directly from the training data.

**Examples:**

- Learning rate
    
- Batch size
    
- Number of epochs
    
- Number of hidden layers
    
- Number of neurons
    
- Dropout rate
    
- Weight decay
    
- Optimizer type
    

### 2.1 Parameters vs Hyperparameters

|Parameters|Hyperparameters|
|---|---|
|Learned during training|Configured by the developer or tuning algorithm|
|Updated through optimization|Control the training process and model configuration|
|Examples: weights and biases|Examples: learning rate and batch size|

> [!example] Example  
> In an ANN:
> 
> - Weight = 0.45 → Model parameter
>     
> - Learning rate = 0.001 → Hyperparameter
>     
> - Bias = 0.12 → Model parameter
>     
> - Batch size = 64 → Hyperparameter
>     

## 3. Hyperparameters to Tune in ANN

In this experiment, we tune eight important hyperparameters.

### 3.1 Architectural Hyperparameters

These determine the structure of the neural network.

|Hyperparameter|Meaning|
|---|---|
|Number of hidden layers|Number of intermediate layers|
|Number of neurons|Number of neurons in each hidden layer|

**Example:**

```
Input Layer: 784 neurons
Hidden Layer 1: 256 neurons
Hidden Layer 2: 128 neurons
Output Layer: 10 neurons
```

### 3.2 Training Hyperparameters

These control the learning process.

|Hyperparameter|Meaning|
|---|---|
|Epochs|Number of complete passes through the training dataset|
|Optimizer|Algorithm used to update weights|
|Learning rate|Controls the size of weight updates|

**Common optimizers:**

- Adam
    
- SGD
    
- RMSprop
    

### 3.3 Regularization and Efficiency Hyperparameters

|Hyperparameter|Meaning|
|---|---|
|Batch size|Number of samples processed before updating weights|
|Dropout rate|Fraction of neurons randomly disabled during training|
|Weight decay (λ)|Regularization technique that penalizes large weights|

> [!tip] Important  
> Weight decay helps reduce overfitting by discouraging excessively large weights. Dropout reduces dependence on particular neurons.

## 4. Introduction to Optuna

**Optuna** is an open-source Python library used for automatic hyperparameter optimization.

It helps us:

- Define a search space.
    
- Generate hyperparameter configurations.
    
- Train models using different configurations.
    
- Evaluate model performance.
    
- Identify the best configuration.
    

Instead of manually trying different values, Optuna automates the experimentation process.

### 4.1 Basic Optuna Workflow

There are three main components:

**1. Objective Function**

Defines what we want to optimize.

Example: Maximize validation accuracy.

**2. Study Object**

Manages the optimization process and stores trial results.

**3. Trial**

Represents one experiment with a particular combination of hyperparameters.

```mermaid
flowchart TD
    A["Define Objective Function"] --> B["Define Search Space"]
    B --> C["Create Optuna Study"]
    C --> D["Run Trial"]
    D --> E["Suggest Hyperparameters"]
    E --> F["Build ANN Model"]
    F --> G["Train Model"]
    G --> H["Evaluate Validation Accuracy"]
    H --> I{"More Trials?"}
    I -->|Yes| D
    I -->|No| J["Best Hyperparameters"]
```

## 5. Optuna Implementation

### 5.1 Installation

```
pip install optuna
```

Import the library:

```
import optuna
```

### 5.2 Objective Function

The objective function is the most important part of Optuna.

It defines:

1. Which hyperparameters to tune.
    
2. How the model will be trained.
    
3. How model performance will be evaluated.
    
4. Which metric will be returned.
    

Example:

```
def objective(trial):

    lr = trial.suggest_float("lr", 1e-5, 1e-1, log=True)

    # Build and train model

    accuracy = 0.89

    return accuracy
```

Here, Optuna selects a learning rate between `0.00001` and `0.1`.

The function returns accuracy because our objective is to maximize classification performance.

> [!warning] Important  
> The accuracy above is only a placeholder. In an actual implementation, return the model's measured validation accuracy after training.

### 5.3 Search Space Definition

A search space defines the possible values that Optuna can select.

Common methods:

|Method|Purpose|Example|
|---|---|---|
|`suggest_int()`|Select integer values|`trial.suggest_int("layers", 1, 5)`|
|`suggest_float()`|Select decimal values|`trial.suggest_float("lr", 0.001, 0.1)`|
|`suggest_categorical()`|Select from predefined choices|`trial.suggest_categorical("optimizer", ["Adam", "SGD"])`|

**Examples:**

```
# Integer values
layers = trial.suggest_int("layers", 1, 5)

# Floating-point values
dropout = trial.suggest_float("dropout", 0.1, 0.5)

# Categorical values
optimizer = trial.suggest_categorical(
    "optimizer", ["Adam", "SGD", "RMSprop"]
)
```

**Logarithmic search:**

```
lr = trial.suggest_float(
    "lr", 1e-5, 1e-1, log=True
)
```

When `log=True`, Optuna samples values on a logarithmic scale, which is useful for learning rates because their useful range often spans several orders of magnitude.

### 5.4 Creating a Study

A study manages all optimization trials.

```
study = optuna.create_study(direction="maximize")
```

**Direction:**

|Direction|Meaning|Example|
|---|---|---|
|`maximize`|Find the highest value|Accuracy, F1-score|
|`minimize`|Find the lowest value|Loss, error|

### 5.5 Running Optimization

```
study.optimize(objective, n_trials=10)
```

Here:

- `objective` = Function to execute.
    
- `n_trials=10` = Perform 10 experiments.
    

After completion:

```
print(study.best_params)
print(study.best_value)
```

- `best_params` → Best hyperparameter configuration.
    
- `best_value` → Best objective value.
    

## 6. Dynamic Neural Network Architecture

One of the most useful concepts in this experiment is **Dynamic Model Building**.

Normally, we manually define a neural network architecture.

Example:

```
model = nn.Sequential(
    nn.Linear(784, 256),
    nn.ReLU(),
    nn.Linear(256, 128),
    nn.ReLU(),
    nn.Linear(128, 10)
)
```

This architecture is fixed.

But during hyperparameter tuning, Optuna may suggest:

- 1 hidden layer.
    
- 2 hidden layers.
    
- 3 hidden layers.
    
- Different neuron counts in each layer.
    

Therefore, we need a dynamic architecture that can change according to Optuna's suggestions.

### 6.1 Dynamic Model Building Concept

Instead of writing every layer manually, we:

1. Create an empty list of layers.
    
2. Use a loop to create hidden layers.
    
3. Append each layer to the list.
    
4. Append the output layer.
    
5. Pass all layers to `nn.Sequential`.
    

### 6.2 Dynamic ANN Class

```
import torch.nn as nn

class ANN(nn.Module):

    def __init__(self, num_layers, neurons, dropout):

        super().__init__()

        layers = []

        input_features = 784

        for i in range(num_layers):

            layers.append(
                nn.Linear(input_features, neurons[i])
            )

            layers.append(nn.ReLU())

            layers.append(nn.Dropout(dropout))

            input_features = neurons[i]

        layers.append(nn.Linear(input_features, 10))

        self.model = nn.Sequential(*layers)

    def forward(self, x):

        return self.model(x)
```

**Understanding the code:**

|Code|Explanation|
|---|---|
|`num_layers`|Number of hidden layers|
|`neurons`|List containing neurons per hidden layer|
|`layers = []`|Stores all network layers|
|`nn.Linear()`|Creates a fully connected layer|
|`nn.ReLU()`|Applies activation function|
|`nn.Dropout()`|Applies dropout regularization|
|`input_features = neurons[i]`|Updates input size for the next layer|
|`nn.Sequential(*layers)`|Unpacks the list into sequential layers|

> [!important] Why `*layers`?  
> The `*` operator unpacks a Python list into individual arguments.
> 
> For example:
> 
> ```
> layers = [layer1, layer2, layer3]
> 
> nn.Sequential(*layers)
> ```
> 
> Is equivalent to:
> 
> ```
> nn.Sequential(layer1, layer2, layer3)
> ```

### 6.3 Dynamic Architecture Example

Suppose Optuna selects:

```
num_layers = 3
neurons = [256, 128, 64]
```

The resulting architecture becomes:

```mermaid
flowchart TD
    A["Input: 784"] --> B["Linear: 784 → 256"]
    B --> C["ReLU + Dropout"]
    C --> D["Linear: 256 → 128"]
    D --> E["ReLU + Dropout"]
    E --> F["Linear: 128 → 64"]
    F --> G["ReLU + Dropout"]
    G --> H["Output: 10"]
```

The architecture changes automatically whenever Optuna suggests different values.

## 7. Complete Hyperparameter Tuning Strategy

The experiment is divided into two rounds.

### Round 1: Basic Tuning

Initially, tune only two hyperparameters to understand how Optuna works.

For example:

- Learning rate
    
- Number of hidden layers
    

This makes the optimization process easier to understand.

### Round 2: Comprehensive Tuning

After understanding the framework, tune all eight hyperparameters.

|No.|Hyperparameter|Search Space Example|
|---|---|---|
|1|Hidden layers|1–5|
|2|Neurons per layer|32–512|
|3|Epochs|10–50|
|4|Optimizer|Adam, SGD, RMSprop|
|5|Learning rate|1e-5–1e-1|
|6|Batch size|32, 64, 128, 256|
|7|Dropout|0.0–0.5|
|8|Weight decay|1e-6–1e-2|

_These are illustrative search ranges, not guaranteed optimal values._

### 7.1 Conditional Optimizer Selection

Optuna can select an optimizer from multiple choices.

```
optimizer_name = trial.suggest_categorical(
    "optimizer",
    ["Adam", "SGD", "RMSprop"]
)

if optimizer_name == "Adam":

    optimizer = torch.optim.Adam(
        model.parameters(), lr=lr, weight_decay=weight_decay
    )

elif optimizer_name == "SGD":

    optimizer = torch.optim.SGD(
        model.parameters(), lr=lr, weight_decay=weight_decay
    )

else:

    optimizer = torch.optim.RMSprop(
        model.parameters(), lr=lr, weight_decay=weight_decay
    )
```

The optimizer is selected dynamically based on the trial's suggested value.

### 7.2 Overall Objective Function Structure

```
def objective(trial):

    # 1. Suggest hyperparameters
    num_layers = trial.suggest_int("num_layers", 1, 5)

    neurons = [
        trial.suggest_int(f"neurons_{i}", 32, 512)
        for i in range(num_layers)
    ]

    lr = trial.suggest_float("lr", 1e-5, 1e-1, log=True)

    batch_size = trial.suggest_categorical(
        "batch_size", [32, 64, 128, 256]
    )

    dropout = trial.suggest_float("dropout", 0.0, 0.5)

    weight_decay = trial.suggest_float(
        "weight_decay", 1e-6, 1e-2, log=True
    )

    epochs = trial.suggest_int("epochs", 10, 50)

    optimizer_name = trial.suggest_categorical(
        "optimizer", ["Adam", "SGD", "RMSprop"]
    )

    # 2. Build dynamic model
    model = ANN(num_layers, neurons, dropout)

    # 3. Create optimizer
    if optimizer_name == "Adam":
        optimizer = torch.optim.Adam(
            model.parameters(), lr=lr, weight_decay=weight_decay
        )

    elif optimizer_name == "SGD":
        optimizer = torch.optim.SGD(
            model.parameters(), lr=lr, weight_decay=weight_decay
        )

    else:
        optimizer = torch.optim.RMSprop(
            model.parameters(), lr=lr, weight_decay=weight_decay
        )

    # 4. Train model
    # Use the selected batch size and epochs.
    # Evaluate on validation data.

    # 5. Return validation accuracy
    return validation_accuracy
```

> [!warning] Implementation Note  
> This is the objective-function structure, not a standalone runnable training script. It assumes `torch`, the data loaders, and the training/evaluation logic are defined. The batch size must be applied when constructing the DataLoader, and the validation accuracy must be calculated after training. For a fair comparison, keep the validation dataset separate from training data.

## 8. Executing Optuna Trials

After defining the objective function:

```
study = optuna.create_study(
    direction="maximize"
)

study.optimize(
    objective,
    n_trials=10
)

print("Best Parameters:", study.best_params)

print("Best Accuracy:", study.best_value)
```

### 8.1 What Happens During Trials?

Each trial represents one complete experiment.

|Trial|Learning Rate|Hidden Layers|Optimizer|Accuracy|
|---|---|---|---|---|
|1|0.01|2|SGD|84.2%|
|2|0.001|3|Adam|87.5%|
|3|0.005|2|RMSprop|85.1%|
|4|0.0005|3|Adam|89.7%|

_Illustrative results for understanding the concept._

Optuna compares the performance of different trials and keeps track of the best configuration.

> [!success] Experiment Result  
> In the discussed CampusX experiment, the model achieved approximately **89.7% accuracy** after hyperparameter tuning.
> 
> This demonstrates how systematic experimentation can improve performance compared with an initial manually selected configuration.

## 9. Experiment Tracking using MLflow

After hyperparameter tuning, another important task is tracking experiments.

**Experiment Tracking** means recording the configuration, performance, and results of different model experiments.

Why is it necessary?

Suppose we run 50 trials.

We need to know:

- Which learning rate produced the best accuracy?
    
- Which optimizer performed better?
    
- Did increasing the number of layers improve performance?
    
- Which batch size worked best?
    
- Which configuration produced the lowest validation loss?
    

Manually remembering all these results is difficult.

This is where MLflow becomes useful.

### 9.1 What is MLflow?

**MLflow** is an open-source platform for managing the machine learning lifecycle, including experiment tracking.

It can record:

|Component|What is recorded|
|---|---|
|Parameters|Learning rate, batch size, epochs|
|Metrics|Accuracy, loss, F1-score|
|Artifacts|Model files, plots, reports|
|Models|Saved trained models|

### 9.2 Optuna vs MLflow

|Optuna|MLflow|
|---|---|
|Hyperparameter optimization|Experiment tracking|
|Suggests configurations|Records configurations|
|Runs optimization trials|Records trial results|
|Finds best hyperparameters|Helps compare experiments|
|Optimization-focused|Tracking and lifecycle-focused|

**Together:**

- Optuna finds promising configurations.
    
- MLflow records and organizes experiments.
    
- Engineers analyze the results to make better decisions.
    

### 9.3 Experiment Tracking Workflow

```mermaid
flowchart TD
    A["Optuna Trial"] --> B["Select Hyperparameters"]
    B --> C["Train ANN"]
    C --> D["Evaluate Model"]
    D --> E["Log Parameters in MLflow"]
    D --> F["Log Metrics in MLflow"]
    D --> G["Save Model / Artifacts"]
    E --> H["Experiment Dashboard"]
    F --> H
    G --> H
    H --> I["Analyze and Compare Trials"]
```

### 9.4 Visualization and Analysis

Experiment tracking tools help visualize relationships between hyperparameters and performance.

For example:

- Learning rate vs accuracy
    
- Batch size vs accuracy
    
- Number of layers vs accuracy
    
- Optimizer vs accuracy
    

These visualizations help identify patterns and understand model behavior.

> [!tip] Engineering Insight  
> A high-performing trial tells us which configuration worked. Experiment analysis helps us understand why certain configurations performed better.

## 10. Important Concepts to Remember

|Concept|Meaning|
|---|---|
|Hyperparameter Tuning|Finding suitable hyperparameter values|
|Optuna|Automatic hyperparameter optimization library|
|Objective Function|Function that evaluates each trial|
|Search Space|Range of possible hyperparameter values|
|Study|Manages the optimization process|
|Trial|One experiment|
|`suggest_int()`|Suggests integer values|
|`suggest_float()`|Suggests decimal values|
|`suggest_categorical()`|Suggests values from predefined choices|
|Dynamic ANN|Neural network whose architecture changes programmatically|
|Experiment Tracking|Recording and comparing model experiments|
|MLflow|Platform for tracking ML experiments|

## 11. Complete Conceptual Workflow

```mermaid
flowchart TD
    A["Dataset: Fashion MNIST"] --> B["Define Hyperparameters"]
    B --> C["Define Search Space"]
    C --> D["Create Optuna Study"]
    D --> E["Generate Trial"]
    E --> F["Build Dynamic ANN"]
    F --> G["Train Model"]
    G --> H["Calculate Validation Accuracy"]
    H --> I["Track Results using MLflow"]
    I --> J{"More Trials?"}
    J -->|Yes| E
    J -->|No| K["Select Best Configuration"]
    K --> L["Retrain / Evaluate Final Model"]
```

---

## 12. Practical Engineering Considerations

A few important points make hyperparameter tuning more reliable in real projects:

1. **Use validation data:** Optimize using validation accuracy, not test accuracy. Keep the test set untouched until final evaluation.
    
2. **Avoid overfitting:** A configuration with high training accuracy but poor validation accuracy is not necessarily good.
    
3. **Control randomness:** Use consistent random seeds where possible to make experiments more comparable.
    
4. **Use pruning:** Optuna supports pruning, which stops unpromising trials early and saves computation.
    
5. **Save experiments:** Store parameters, metrics, and model artifacts so results can be reproduced.
    
6. **Retrain the best configuration:** After tuning, train and evaluate the selected configuration properly before deployment.
    

> [!warning] Important Distinction  
> The best hyperparameters do not guarantee the best generalization performance. Final evaluation must happen on unseen test data.

## 13. Quick Revision

- Hyperparameter tuning automates the search for better model configurations.
    
- Optuna is used to perform automatic hyperparameter optimization.
    
- The objective function defines what we want to maximize or minimize.
    
- The search space defines possible hyperparameter values.
    
- A study manages multiple trials.
    
- Every trial represents one experiment.
    
- `suggest_int()`, `suggest_float()` and `suggest_categorical()` define search spaces.
    
- Dynamic ANN architecture allows the number of hidden layers and neurons to change automatically.
    
- Optuna can tune architecture, optimizer, learning rate, epochs, batch size, dropout and weight decay.
    
- MLflow records parameters, metrics and artifacts.
    
- Optuna optimizes; MLflow tracks.
    
- Validation data should guide tuning, while the test set should be reserved for final evaluation.
    

## 14. Final Understanding

The central idea of this entire topic is:

**Don't guess the best model configuration. Experiment systematically, measure performance, compare results, and select the configuration that generalizes best.**

```
Optuna  →  Hyperparameter Optimization
PyTorch →  Model Building and Training
MLflow  →  Experiment Tracking
```


[[Lec_10.0_Optuna]]
