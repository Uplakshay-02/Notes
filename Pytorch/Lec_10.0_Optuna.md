---

title: "Optuna – Hyperparameter Optimization Framework"  
subject: "Deep Learning"  
topic: "Hyperparameter Tuning"  
tags:

- Deep-Learning
    
- Machine-Learning
    
- Optuna
    
- Hyperparameter-Optimization
    
- Bayesian-Optimization
    
- Experiment-Tracking
    

---

# Optuna – Hyperparameter Optimization Framework

> [!abstract] Core Concept  
> **Optuna** is an open-source hyperparameter optimization framework that automatically searches for the best hyperparameter configuration for a machine learning model.
> 
> Unlike traditional Grid Search and Random Search, Optuna can use intelligent optimization algorithms such as **TPE (Tree-structured Parzen Estimator)** to learn from previous experiments and suggest promising configurations for future trials.

---

## 1. The Problem with Traditional Hyperparameter Tuning

Before understanding Optuna, we need to understand why traditional hyperparameter tuning methods can be inefficient.

Suppose we are building a machine learning model and want to optimize:

- Learning rate
    
- Number of hidden layers
    
- Batch size
    
- Number of neurons
    
- Optimizer
    

Every possible combination represents a different experiment.

The challenge is finding the best combination without wasting excessive computational resources.

There are two traditional approaches:

### 1.1 Grid Search

**Grid Search** is a hyperparameter tuning technique that tests every possible combination of predefined hyperparameter values.

**Example:**

Suppose we have two hyperparameters:

```
learning_rates = [0.01, 0.001, 0.0001]
batch_sizes = [32, 64, 128]
```

Grid Search tests all possible combinations.

|Trial|Learning Rate|Batch Size|
|---|---|---|
|1|0.01|32|
|2|0.01|64|
|3|0.01|128|
|4|0.001|32|
|5|0.001|64|
|6|0.001|128|
|7|0.0001|32|
|8|0.0001|64|
|9|0.0001|128|

Total combinations:

$$
3 \times 3 = 9  
$$

**Advantages:**

- Tests every combination in the defined grid.
    
- Easy to understand and implement.
    
- Can find the best combination within the specified grid.
    

**Disadvantages:**

- Computationally expensive.
    
- Becomes impractical when the number of hyperparameters increases.
    
- May waste time testing unpromising combinations.
    

> [!warning] Limitation  
> Grid Search is exhaustive only within the predefined grid. It does not guarantee the global optimum across all possible hyperparameter values.

### 1.2 Random Search

**Random Search** selects random combinations of hyperparameters from the defined search space.

Instead of testing every combination, it evaluates a fixed number of randomly selected configurations.

**Example:**

```
learning_rate = random.choice([0.01, 0.001, 0.0001])

batch_size = random.choice([32, 64, 128])
```

The selected combination is evaluated, and the process repeats.

**Advantages:**

- Usually requires fewer experiments than exhaustive Grid Search.
    
- Can explore a wider range of values.
    
- Works well when only a few hyperparameters significantly influence performance.
    

**Disadvantages:**

- Does not learn from previous experiments.
    
- May repeatedly explore unpromising regions.
    
- Can miss better configurations due to random sampling.
    

### 1.3 Grid Search vs Random Search

|Feature|Grid Search|Random Search|
|---|---|---|
|Selection|Every predefined combination|Random combinations|
|Search strategy|Exhaustive within grid|Random sampling|
|Computational cost|Usually high|Adjustable|
|Learns from previous trials|No|No|
|Repeated experiments|No duplicate grid combinations|Possible|
|Main limitation|Too many combinations|No intelligent feedback|

> [!important] Main Problem  
> Both Grid Search and Random Search generally select configurations without learning from the performance of previous trials.
> 
> This creates an opportunity for more intelligent optimization methods.

---

## 2. Bayesian Optimization

**Bayesian Optimization** is an intelligent optimization technique that uses the results of previous experiments to decide which hyperparameter configuration should be tested next.

Instead of selecting configurations blindly, it builds a probabilistic model of the relationship between:

- Hyperparameters (input).
    
- Model performance (output).
    

It then uses this information to select promising configurations.

### 2.1 How Bayesian Optimization Works

Suppose we want to maximize model accuracy by finding the best learning rate.

Initially, the optimizer has no knowledge about which learning rate is best.

**Step 1: Initial Trials**

It evaluates a few configurations.

|Trial|Learning Rate|Accuracy|
|---|---|---|
|1|0.01|82%|
|2|0.001|88%|
|3|0.0001|85%|

**Step 2: Learn from Results**

The optimizer analyzes the relationship between learning rate and accuracy.

It identifies that the region around `0.001` appears promising.

**Step 3: Suggest Better Configurations**

Instead of randomly selecting another value, it focuses more on promising regions while retaining some exploration.

**Step 4: Repeat**

The process continues until the trial budget is exhausted or another stopping condition is reached.

```mermaid
flowchart TD
    A["Define Hyperparameter Search Space"] --> B["Run Initial Trials"]
    B --> C["Evaluate Model Performance"]
    C --> D["Build / Update Probabilistic Model"]
    D --> E["Select Promising Next Configuration"]
    E --> F["Run New Trial"]
    F --> G["Record Performance"]
    G --> D
```

### 2.2 Exploration vs Exploitation

Bayesian optimization balances two important ideas.

|Concept|Meaning|
|---|---|
|Exploration|Try less-explored configurations to discover potentially better regions|
|Exploitation|Focus on configurations predicted to perform well|

**Example:**

- Exploration: Test learning rate `0.05` even though nearby configurations have not been explored.
    
- Exploitation: Test learning rate `0.0012` because previous experiments suggest this region performs well.
    

> [!tip] Remember  
> Exploration discovers new possibilities, while exploitation takes advantage of existing knowledge.
> 
> A good optimization strategy balances both.

### 2.3 Bayesian Optimization vs Traditional Search

|Feature|Grid Search|Random Search|Bayesian Optimization|
|---|---|---|---|
|Tests combinations|Every grid combination|Random combinations|Intelligently selected combinations|
|Uses previous results|No|No|Yes|
|Search efficiency|Often low in large spaces|Better with limited budgets|Can be more efficient|
|Next trial selection|Predefined|Random|Based on previous observations|
|Main strength|Exhaustive grid evaluation|Simple broad exploration|Adaptive optimization|

> [!note] Important  
> Bayesian Optimization is not guaranteed to find the global optimum. Its effectiveness depends on the search space, optimization algorithm, trial budget, and objective function.

---

## 3. Introduction to Optuna

**Optuna** is an open-source framework for automating hyperparameter optimization.

It provides an efficient way to:

- Define hyperparameter search spaces.
    
- Generate configurations.
    
- Train and evaluate models.
    
- Learn from previous trials.
    
- Find promising hyperparameter combinations.
    
- Visualize optimization results.
    

### 3.1 Why Use Optuna?

| Feature                  | Benefit                                            |
| ------------------------ | -------------------------------------------------- |
| Intelligent sampling     | Uses previous trial results                        |
| Flexible search spaces   | Supports dynamic hyperparameter selection          |
| Visualization            | Helps analyze optimization results                 |
| Pruning                  | Stops unpromising trials early                     |
| Multiple samplers        | Supports different optimization strategies         |
| Distributed optimization | Supports parallel and distributed trials           |
| Framework integration    | Works with PyTorch, Scikit-Learn, Keras and others |

### 3.2 Optuna Workflow

```mermaid
flowchart TD
    A["Define Objective Function"] --> B["Define Search Space"]
    B --> C["Create Study"]
    C --> D["Select Sampler"]
    D --> E["Generate Trial"]
    E --> F["Train and Evaluate Model"]
    F --> G["Return Objective Metric"]
    G --> H["Update Optimization Knowledge"]
    H --> I{"More Trials?"}
    I -->|Yes| E
    I -->|No| J["Best Hyperparameters"]
```

---

## 4. Key Concepts in Optuna

There are four fundamental components to understand.

### 4.1 Study

A **Study** represents the complete optimization process.

It manages multiple trials and stores their results.

```
import optuna

study = optuna.create_study(
    direction="maximize"
)
```

Here:

- `create_study()` creates an optimization study.
    
- `direction="maximize"` tells Optuna to maximize the objective value.
    

**Direction options:**

| Direction  | Purpose                | Example            |
| ---------- | ---------------------- | ------------------ |
| `maximize` | Find the highest value | Accuracy, F1-score |
| `minimize` | Find the lowest value  | Loss, error        |

### 4.2 Trial

A **Trial** represents one experiment with a particular combination of hyperparameter values.

For example:

```
Trial 1:
Learning Rate = 0.01
Batch Size = 32
Accuracy = 84%

Trial 2:
Learning Rate = 0.001
Batch Size = 64
Accuracy = 89%
```

Each trial uses its own selected configuration.

### 4.3 Objective Function

The **Objective Function** defines the experiment that Optuna must perform.

It includes:

1. Hyperparameter selection.
    
2. Model creation.
    
3. Model training.
    
4. Model evaluation.
    
5. Returning the objective metric.
    

Example:

```
def objective(trial):

    lr = trial.suggest_float(
        "learning_rate", 1e-5, 1e-1, log=True
    )

    accuracy = train_model(lr)

    return accuracy
```

Here, Optuna attempts to maximize the returned accuracy.

### 4.4 Sampler

A **Sampler** is the algorithm responsible for suggesting hyperparameter values for each new trial.

It decides which configurations should be evaluated.

Examples:

- TPE Sampler
    
- Random Sampler
    
- Grid Sampler
    
- CMA-ES Sampler
    

> [!important] Remember
> 
> - Study = Complete optimization session.
>     
> - Trial = One experiment.
>     
> - Objective Function = Defines what to optimize.
>     
> - Sampler = Decides which configuration to test next.
>     

---

## 5. TPE – Tree-structured Parzen Estimator

**TPE (Tree-structured Parzen Estimator)** is a model-based optimization algorithm used by Optuna to suggest promising hyperparameter configurations.

It is the default sampler used by Optuna when a study is created without explicitly specifying another sampler.

### 5.1 How TPE Works

TPE analyzes the results of previous trials and separates observations into two groups:

- **Good trials:** Configurations that produced relatively better objective values.
    
- **Bad trials:** Configurations that produced relatively worse objective values.
    

It models the probability distributions of hyperparameters for these two groups.

For a minimization objective, the distributions are commonly represented as:

$$
l(x) = p(x \mid y < y^*)  
$$

$$
g(x) = p(x \mid y \geq y^*)  
$$

Where:

- (x) = Hyperparameter configuration.
    
- (y) = Objective value.
    
- (y^*) = Threshold separating good and bad observations.
    
- (l(x)) = Distribution associated with good trials.
    
- (g(x)) = Distribution associated with bad trials.
    

TPE then selects configurations using the ratio:

$$
\frac{l(x)}{g(x)}  
$$

It generally favors configurations with a higher ratio.

For maximization objectives, the good and bad groups are defined according to higher objective values instead.

### 5.2 TPE Workflow

```mermaid
flowchart TD
    A["Previous Trial Results"] --> B["Separate Good and Bad Trials"]
    B --> C["Estimate l(x) from Good Trials"]
    B --> D["Estimate g(x) from Bad Trials"]
    C --> E["Compare l(x) / g(x)"]
    D --> E
    E --> F["Select Promising Configuration"]
    F --> G["Execute New Trial"]
    G --> A
```

> [!tip] Understanding TPE  
> TPE learns from past experiments instead of selecting the next configuration completely randomly.
> 
> It uses probability distributions to identify configurations that are more promising.

---

## 6. Practical Implementation of Optuna

### 6.1 Installation

```
pip install optuna
```

Import:

```
import optuna
```

### 6.2 Define Objective Function

```
def objective(trial):

    lr = trial.suggest_float(
        "learning_rate", 1e-5, 1e-1, log=True
    )

    batch_size = trial.suggest_categorical(
        "batch_size", [32, 64, 128]
    )

    accuracy = train_model(lr, batch_size)

    return accuracy
```

### 6.3 Create a Study

```
study = optuna.create_study(
    direction="maximize"
)
```

### 6.4 Run Optimization

```
study.optimize(
    objective,
    n_trials=50
)
```

Here, Optuna executes 50 trials and attempts to maximize accuracy.

### 6.5 Extract Best Results

```
print("Best Parameters:", study.best_params)

print("Best Accuracy:", study.best_value)
```

**Output example:**

```
Best Parameters:
{
    'learning_rate': 0.001,
    'batch_size': 64
}

Best Accuracy:
0.89
```

_Example output for understanding._

---

## 7. Different Samplers in Optuna

One of Optuna's advantages is that it supports different sampling algorithms.

We can change the sampler depending on our optimization requirements.

### 7.1 TPE Sampler

Uses previous trial results to suggest promising configurations.

```
sampler = optuna.samplers.TPESampler()

study = optuna.create_study(
    direction="maximize",
    sampler=sampler
)
```

**Use case:** Intelligent, adaptive hyperparameter optimization.

### 7.2 Random Sampler

Selects configurations randomly from the search space.

```
sampler = optuna.samplers.RandomSampler()

study = optuna.create_study(
    direction="maximize",
    sampler=sampler
)
```

**Use case:** Baseline experimentation and random exploration.

### 7.3 Grid Sampler

Tests combinations from predefined categorical search spaces.

```
search_space = {
    "lr": [0.01, 0.001, 0.0001],
    "batch_size": [32, 64, 128]
}

sampler = optuna.samplers.GridSampler(
    search_space
)

study = optuna.create_study(
    direction="maximize",
    sampler=sampler
)
```

**Use case:** Exhaustive evaluation of a small, predefined search space.

### 7.4 Sampler Comparison

|Sampler|Strategy|Learns from Previous Trials?|
|---|---|---|
|TPESampler|Model-based adaptive sampling|Yes|
|RandomSampler|Random selection|No|
|GridSampler|Predefined combinations|No|
|CmaEsSampler|Evolutionary distribution-based search|Yes|

> [!note] Important  
> Optuna is a flexible optimization framework, not a single optimization algorithm. Its sampler determines the search strategy.

---

## 8. Visualization in Optuna

Optuna provides built-in visualization tools to understand how hyperparameters affect model performance.

These plots help developers analyze optimization behavior rather than only looking at the final accuracy.

### 8.1 Optimization History Plot

Shows the objective value of each trial and how optimization progresses.

```
from optuna.visualization import plot_optimization_history

fig = plot_optimization_history(study)

fig.show()
```

**What it tells us:**

- Performance of individual trials.
    
- Best objective value achieved so far.
    
- Whether optimization is improving.
    

### 8.2 Parallel Coordinate Plot

Shows relationships between multiple hyperparameters and objective values.

```
from optuna.visualization import plot_parallel_coordinate

fig = plot_parallel_coordinate(study)

fig.show()
```

**What it tells us:**

- How different hyperparameter combinations perform.
    
- Which configurations are associated with better results.
    

### 8.3 Contour Plot

Shows the relationship between two hyperparameters and the objective value.

```
from optuna.visualization import plot_contour

fig = plot_contour(study)

fig.show()
```

**Example:** Learning rate vs batch size.

It helps identify promising combinations of two hyperparameters.

### 8.4 Hyperparameter Importance Plot

Estimates how strongly each hyperparameter influences the objective values observed in the completed study.

```
from optuna.visualization import plot_param_importances

fig = plot_param_importances(study)

fig.show()
```

**What it tells us:**

- Which hyperparameters appear more influential.
    
- Which parameters may have relatively less influence.
    

> [!warning] Important  
> Hyperparameter importance is an estimate based on observed trials. It does not prove causation or guarantee that a parameter will have the same importance in another dataset or search space.

### 8.5 Visualization Summary

|Plot|Purpose|
|---|---|
|Optimization History|Track objective performance across trials|
|Parallel Coordinates|Compare multiple hyperparameters together|
|Contour Plot|Understand interactions between two hyperparameters|
|Parameter Importance|Estimate the influence of individual hyperparameters|

---

## 9. Define-by-Run: Dynamic Search Spaces

One of the most important features of Optuna is **Define-by-Run**.

It means that the search space is defined dynamically while executing the objective function.

Unlike approaches that require a completely predefined search space, Optuna allows the search space to depend on previous hyperparameter choices.

### 9.1 Example: Dynamic Number of Layers

Suppose we want to optimize the number of hidden layers in an ANN.

```
def objective(trial):

    num_layers = trial.suggest_int(
        "num_layers", 1, 5
    )

    neurons = []

    for i in range(num_layers):

        n = trial.suggest_int(
            f"neurons_layer_{i}", 32, 512
        )

        neurons.append(n)

    return train_model(num_layers, neurons)
```

**How it works:**

If Optuna selects:

```
num_layers = 2
```

It suggests:

- `neurons_layer_0`
    
- `neurons_layer_1`
    

If Optuna selects:

```
num_layers = 4
```

It suggests:

- `neurons_layer_0`
    
- `neurons_layer_1`
    
- `neurons_layer_2`
    
- `neurons_layer_3`
    

Therefore, the search space changes according to the selected number of layers.

### 9.2 Selecting Different Algorithms

Optuna can also choose between different machine learning algorithms within a single study.

```
def objective(trial):

    model_name = trial.suggest_categorical(
        "model",
        ["SVM", "RandomForest"]
    )

    if model_name == "SVM":

        C = trial.suggest_float(
            "C", 0.1, 10.0
        )

        model = SVC(C=C)

    else:

        n_estimators = trial.suggest_int(
            "n_estimators", 50, 300
        )

        model = RandomForestClassifier(
            n_estimators=n_estimators
        )

    return train_and_evaluate(model)
```

Here, the search space depends on the selected algorithm.

- If SVM is selected, tune `C`.
    
- If Random Forest is selected, tune `n_estimators`.
    

This allows us to optimize both the model choice and its hyperparameters.

> [!success] Key Advantage  
> Define-by-Run allows Optuna to handle conditional and dynamic search spaces, making it suitable for complex machine learning pipelines.

---

## 10. Advanced Features of Optuna

### 10.1 Pruning

**Pruning** means stopping unpromising trials before they complete all training epochs.

Suppose we are training 50 trials for 100 epochs.

Some configurations may perform poorly even after the first few epochs.

Instead of wasting resources on these trials, Optuna can terminate them early.

```
if trial.should_prune():
    raise optuna.TrialPruned()
```

**Benefits:**

- Saves computational resources.
    
- Reduces unnecessary training.
    
- Allows more experiments within the same time budget.
    

### 10.2 Distributed Optimization

Optuna supports running optimization trials across multiple processes and machines using shared storage.

This allows multiple workers to contribute to the same study.

```
             Shared Optuna Storage
                      |
          -------------------------
          |           |           |
       Worker 1    Worker 2    Worker 3
          |           |           |
       Trial 1     Trial 2     Trial 3
          |           |           |
          -------- Results --------
                      |
               Best Configuration
```

**Benefits:**

- Faster experimentation when trials can run in parallel.
    
- Better utilization of available computing resources.
    
- Scalability for larger optimization workloads.
    

### 10.3 Framework Integration

Optuna integrates with popular machine learning and deep learning libraries.

|Framework|Application|
|---|---|
|Scikit-Learn|Traditional machine learning|
|PyTorch|Deep learning|
|Keras|Neural network development|
|MLflow|Experiment tracking|

---

## 11. Optuna vs MLflow

These two tools are often used together, but their purposes are different.

|Optuna|MLflow|
|---|---|
|Hyperparameter optimization|Experiment tracking and model lifecycle management|
|Suggests configurations|Records configurations|
|Manages optimization trials|Logs parameters and metrics|
|Identifies promising hyperparameters|Helps compare and reproduce experiments|
|Provides optimization visualizations|Provides experiment and model management|

### Combined Workflow

```
flowchart TD
    A["Optuna"] --> B["Suggest Hyperparameters"]
    B --> C["Train Model"]
    C --> D["Evaluate Model"]
    D --> E["Log Parameters and Metrics in MLflow"]
    E --> F["Compare Experiments"]
    F --> G["Select Best Model Configuration"]
```

**Remember:**

- Optuna = Find better hyperparameters.
    
- MLflow = Record and manage experiments.
    

---

## 12. Complete Optuna Workflow

The complete process can be summarized as follows:

```mermaid
flowchart TD
    A["Import Optuna"] --> B["Define Objective Function"]
    B --> C["Define Search Space"]
    C --> D["Select Sampler"]
    D --> E["Create Study"]
    E --> F["Run Optimization"]
    F --> G["Execute Trials"]
    G --> H["Train and Evaluate Models"]
    H --> I["Update Sampler"]
    I --> J{"Trials Remaining?"}
    J -->|Yes| G
    J -->|No| K["Extract Best Parameters"]
    K --> L["Visualize Results"]
    L --> M["Train Final Model"]
    M --> N["Evaluate on Test Dataset"]
```

---

## 13. Important Concepts to Remember

|Concept|Definition|
|---|---|
|Grid Search|Tests all predefined combinations|
|Random Search|Tests randomly selected combinations|
|Bayesian Optimization|Uses previous experiments to guide future experiments|
|Optuna|Hyperparameter optimization framework|
|Study|Complete optimization session|
|Trial|One experiment|
|Objective Function|Defines the optimization task|
|Sampler|Suggests hyperparameter configurations|
|TPE|Model-based sampler using probability distributions|
|Exploration|Searching less-explored regions|
|Exploitation|Searching promising regions|
|Define-by-Run|Dynamically defines search spaces|
|Pruning|Stops unpromising trials early|
|Distributed Optimization|Runs trials across multiple workers|
|MLflow|Experiment tracking and model lifecycle platform|

---

## 14. Quick Revision

**Traditional Methods**

- Grid Search tests every predefined combination.
    
- Random Search tests random combinations.
    
- Both generally do not learn from previous trials.
    

**Bayesian Optimization**

- Uses previous experimental results.
    
- Models the relationship between hyperparameters and performance.
    
- Balances exploration and exploitation.
    

**Optuna**

- Open-source hyperparameter optimization framework.
    
- Uses studies, trials, objective functions and samplers.
    
- TPE is its default sampler.
    
- Supports dynamic search spaces through Define-by-Run.
    
- Provides built-in visualization and pruning.
    

**Advanced Features**

- Multiple samplers.
    
- Optimization visualization.
    
- Early stopping through pruning.
    
- Distributed optimization.
    
- Integration with PyTorch, Keras, Scikit-Learn and MLflow.
    

---

## 15. Final Understanding

The main evolution of hyperparameter tuning is:

```
Grid Search
    ↓
Random Search
    ↓
Bayesian Optimization
    ↓
Optuna
```

The important distinction is that Optuna does not simply test different hyperparameter combinations. It can learn from previous experiments and intelligently suggest promising configurations.

**The goal is to make model optimization more systematic, efficient, reproducible, and data-driven.**