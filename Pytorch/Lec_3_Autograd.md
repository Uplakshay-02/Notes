

# PyTorch – Autograd (Automatic Differentiation)

> [!abstract] Core Concept  
> **Autograd** is PyTorch's automatic differentiation engine that calculates gradients (derivatives) of tensors automatically. It is essential for training neural networks because it computes gradients required by optimization algorithms such as Gradient Descent.

## 1. Why is Autograd Necessary?

Neural networks consist of multiple nested mathematical functions. During training, we need to calculate how much the **loss changes with respect to model parameters (weights and biases)**.

### 1.1 The Challenge of Derivatives

Consider a simple function:

$$  
y=x^2  
$$

Its derivative is:

$$  
\frac{dy}{dx}=2x  
$$

For simple functions, calculating derivatives manually is easy. However, neural networks contain:

- Multiple layers.
    
- Thousands or millions of parameters.
    
- Nested mathematical operations.
    
- Complex relationships between inputs, weights and outputs.
    

Calculating all derivatives manually becomes extremely difficult.

### 1.2 Chain Rule

The **Chain Rule** is used to calculate derivatives of composite (nested) functions.

If:

$$  
y=f(u), \quad u=g(x)  
$$

Then:

$$  
\frac{dy}{dx}=\frac{dy}{du}\times\frac{du}{dx}  
$$

For example:

$$  
y=(x^2+3)^2  
$$

Let:

$$  
u=x^2+3  
$$

Then:

$$  
\frac{dy}{dx}=2u\times 2x  
$$

$$  
\boxed{\frac{dy}{dx}=4x(x^2+3)}  
$$

Autograd automatically applies the chain rule across complex computational operations.

---
# Neural Network – Training Process

> [!abstract] Core Concept  
> Neural network training involves calculating predictions, measuring errors, computing gradients and updating model parameters (weights and biases) to minimize loss.

## 1. Steps in Neural Network Training

1. **Forward Pass:** Compute the network output using input data.
    
2. **Loss Calculation:** Calculate the error between predicted and actual outputs.
    
3. **Backward Pass:** Compute gradients of the loss with respect to model parameters.
    
4. **Parameter Update:** Adjust weights and biases using an optimization algorithm (e.g., Gradient Descent).
    

```mermaid
flowchart TD
    A["Forward Pass"] --> B["Loss Calculation"]
    B --> C["Backward Pass"]
    C --> D["Parameter Update"]
    D --> A
```

## 2. Forward Pass Computation

The forward pass consists of three main operations:

### 2.1 Linear Transformation

Calculates the weighted sum of inputs with bias.

$$  
z=wx+b  
$$

Where:

- $x$ = Input
    
- $w$ = Weight
    
- $b$ = Bias
    
- $z$ = Linear output
    

### 2.2 Activation Function (Sigmoid)

Converts the linear output into a probability between 0 and 1.

$$  
\hat{y}=\sigma(z)=\frac{1}{1+e^{-z}}  
$$

Where $\hat{y}$ represents the predicted probability.

### 2.3 Loss Function (Binary Cross-Entropy)

Measures the difference between the predicted probability and actual target.

$$  
L=-[y\ln(\hat{y})+(1-y)\ln(1-\hat{y})]  
$$

Where:

- $y$ = Actual target (0 or 1).
    
- $\hat{y}$ = Predicted probability.
    
- $L$ = Loss.
    

## 3. Backward Pass (Gradient Calculation)

Backward propagation calculates how the loss changes with respect to weights and biases using the **Chain Rule**.

### 3.1 Gradient with Respect to Weight


$$
\frac{\partial L}{\partial w}
=
\frac{\partial L}{\partial \hat{y}}
\times
\frac{\partial \hat{y}}{\partial z}
\times
\frac{\partial z}{\partial w}
$$  
### 3.2 Gradient with Respect to Bias
$$
\frac{\partial L}{\partial \hat{y}}  
\times  
\frac{\partial \hat{y}}{\partial z}  
\times  
\frac{\partial z}{\partial b}  
$$

These gradients indicate how much the loss changes when the weight or bias changes.

## 4. Parameter Update

The optimizer updates weights and biases using their calculated gradients.

**Gradient Descent:**

$$  
w_{\text{new}}=w-\eta\frac{\partial L}{\partial w}  
$$

$$  
b_{\text{new}}=b-\eta\frac{\partial L}{\partial b}  
$$

Where $\eta$ is the learning rate.

## 5. Complete Training Workflow

```mermaid
flowchart TD
    A["Input Data"] --> B["Linear Transformation: z = wx + b"]
    B --> C["Sigmoid Activation"]
    C --> D["Predicted Output"]
    D --> E["Binary Cross-Entropy Loss"]
    E --> F["Backward Pass"]
    F --> G["Calculate Gradients: dL/dw, dL/db"]
    G --> H["Optimizer: Update w and b"]
    H --> I["Next Training Iteration"]
    I --> B
```

> [!important] Key Relationship  
> **Forward Pass:** Prediction → Loss
> 
> **Backward Pass:** Loss → Gradients
> 
> **Optimizer:** Gradients → Updated Parameters

### 1.3 Solution: PyTorch Autograd

Autograd automates derivative calculations and provides gradients without manually implementing the differentiation process.

**Main purpose:**

- Automatically calculate gradients.
    
- Handle complex nested functions.
    
- Support backpropagation in neural networks.
    
- Provide gradients required by optimizers.
    

```mermaid
flowchart TD
    A["Neural Network"] --> B["Forward Computation"]
    B --> C["Loss Calculation"]
    C --> D["Autograd"]
    D --> E["Gradient Calculation"]
    E --> F["Optimizer"]
    F --> G["Update Weights"]
```

## 2. How Autograd Works

Autograd works using a **Computational Graph** that records mathematical operations performed on tensors.

### 2.1 `requires_grad=True`

By setting `requires_grad=True`, we tell PyTorch to track operations performed on a tensor so that gradients can be calculated later.

**Example:**

```
import torch

x = torch.tensor(2.0, requires_grad=True)

print(x)
```

Output:

```
tensor(2., requires_grad=True)
```

Now PyTorch tracks operations involving `x`.

### 2.2 Computational Graph

A **Computational Graph** is a Directed Acyclic Graph (DAG) representing mathematical operations and their dependencies.

- **Nodes:** Tensors and mathematical operations.
    
- **Edges:** Relationships showing how data flows between operations.
    
- **DAG:** Directed Acyclic Graph; a directed graph without cycles.
    

**Example:**

$$  
y=x^2+3x  
$$

```mermaid
flowchart TD
    A["x"] --> B["x × x"]
    A --> C["3 × x"]
    B --> D["Addition"]
    C --> D
    D --> E["y = x² + 3x"]
```

When `requires_grad=True` is enabled, PyTorch records the operations needed to calculate gradients.

### 2.3 Forward Pass and Backward Pass

**Forward Pass:**

- Performs mathematical operations.
    
- Calculates predictions or output.
    
- Computes the loss.
    

**Backward Pass:**

- Starts from the output (usually the loss).
    
- Traverses the computational graph in reverse.
    
- Applies the chain rule.
    
- Calculates gradients of leaf tensors.
    

```mermaid
flowchart TD
    A["Input Tensor"] --> B["Forward Pass"]
    B --> C["Output / Prediction"]
    C --> D["Loss Calculation"]
    D --> E["Backward Pass"]
    E --> F["Gradient Calculation"]
    F --> G["Update Parameters"]
```

### 2.4 `.backward()` Method

The `.backward()` method initiates automatic gradient calculation.

**Syntax:**

```
output.backward()
```

**Example:**

```
import torch

x = torch.tensor(2.0, requires_grad=True)

y = x ** 2

y.backward()

print(x.grad)
```

Output:

```
tensor(4.)
```

**Explanation:**

Given:

$$  
y=x^2  
$$

Derivative:

$$  
\frac{dy}{dx}=2x  
$$

At $x=2$:

$$  
\frac{dy}{dx}=2(2)=4  
$$

Therefore, `x.grad = 4`.

> [!important] Important  
> `.backward()` calculates gradients and stores them in the `.grad` attribute of leaf tensors that require gradients.

## 3. Practical Examples of Autograd

### 3.1 Example 1 – Simple Mathematical Function
### (take away - if backward() calls then we calculate leaf node)

Consider:

$$  
y=x^2  
$$

**Manual Method:**

$$  
\frac{dy}{dx}=2x  
$$

For $x=5$:

$$  
\frac{dy}{dx}=10  
$$

**Autograd Method:**

```
import torch

x = torch.tensor(5.0, requires_grad=True)

y = x ** 2

y.backward()

print(x.grad)
```

Output:

```
tensor(10.)
```

### 3.2 Example 2 – Nested Function

Consider:

$$  
z=\sin(x^2)  
$$

Using the chain rule:

$$  
\frac{dz}{dx}=\cos(x^2)\times 2x  
$$

**Autograd Implementation:**

```
import torch

x = torch.tensor(2.0, requires_grad=True)

z = torch.sin(x ** 2)

z.backward()

print(x.grad)
```

Output is the derivative evaluated at $x=2$.

**Explanation:**

Autograd automatically handles:

1. Derivative of the outer function `sin()`.
    
2. Derivative of the inner function $x^2$.
    
3. Application of the chain rule.
    

### 3.3 Example 3 – Single Neuron (Perceptron)

A single neuron calculates a weighted sum of inputs followed by an activation function.

**Mathematical Representation:**

$$  
z=wx+b  
$$

$$  
\hat{y}=f(z)  
$$

Where:

- $x$ = Input.
    
- $w$ = Weight.
    
- $b$ = Bias.
    
- $\hat{y}$ = Predicted output.
    
- $f$ = Activation function.
    

The loss measures the difference between predicted and actual output.

**PyTorch Implementation:**

```
import torch

# Parameters
x = torch.tensor(2.0)
w = torch.tensor(3.0, requires_grad=True)
b = torch.tensor(1.0, requires_grad=True)

# Forward pass
z = w * x + b
y_pred = torch.sigmoid(z)

# Actual output
y_true = torch.tensor(1.0)

# Loss calculation
loss = (y_pred - y_true) ** 2

# Backward pass
loss.backward()

# Gradients
print(w.grad)
print(b.grad)
```

**Working:**

```mermaid
flowchart TD
    A["Input x"] --> C["Weighted Sum"]
    B["Weight w"] --> C
    D["Bias b"] --> C
    C --> E["Activation Function"]
    E --> F["Predicted Output"]
    F --> G["Loss Calculation"]
    G --> H["Autograd Backward Pass"]
    H --> I["Gradients of w and b"]
```

Autograd calculates how the loss changes with respect to the weight and bias, allowing an optimizer to update them.

## 4. Autograd with Vector Inputs

Autograd also supports multidimensional tensors and functions involving multiple variables.

For example:

$$  
z=x_1^2+x_2^2  
$$

The partial derivatives are:

$$  
\frac{\partial z}{\partial x_1}=2x_1  
$$

$$  
\frac{\partial z}{\partial x_2}=2x_2  
$$

**PyTorch Implementation:**

```
import torch

x = torch.tensor([2.0, 3.0], requires_grad=True)

z = (x ** 2).sum()

z.backward()

print(x.grad)
```

Output:

```
tensor([4., 6.])
```

**Explanation:**

- Gradient with respect to $x_1=2$ is 4.
    
- Gradient with respect to $x_2=3$ is 6.
    

> [!important] Vector Output  
> By default, `.backward()` requires a scalar output. For a non-scalar output, provide an explicit gradient of the same shape:
> 
> ```
> y.backward(torch.ones_like(y))
> ```
> 
> This calculates a vector-Jacobian product.

## 5. Gradient Accumulation

PyTorch **accumulates gradients by default** whenever `.backward()` is called.

This means new gradients are added to the existing `.grad` values instead of replacing them.

### 5.1 Demonstration

```
import torch

x = torch.tensor(2.0, requires_grad=True)

y = x ** 2

y.backward()
print(x.grad)  # 4

y.backward()
print(x.grad)  # 8
```

Output:

```
tensor(4.)
tensor(8.)
```

**Why does this happen?**

For:

$$  
y=x^2  
$$

$$  
\frac{dy}{dx}=2x=4  
$$

First backward pass:

$$  
x.grad=4  
$$

Second backward pass:

$$  
x.grad=4+4=8  
$$

### 5.2 Clearing Gradients

Gradients must be cleared before the next training iteration when independent gradient calculations are intended.

**Method 1: Using** `**optimizer.zero_grad()**`

```
optimizer.zero_grad()
```

This clears gradients of the parameters managed by the optimizer.

**Method 2: Using** `**.grad.zero_()**`

```
x.grad.zero_()
```

This resets the existing gradient tensor to zero.

**Comparison:**

|Method|Purpose|
|---|---|
|`optimizer.zero_grad()`|Clears gradients of optimizer-managed parameters.|
|`x.grad.zero_()`|Clears the gradient of a particular tensor.|

### 5.3 Gradient Accumulation in Training

```mermaid
flowchart TD
    A["Forward Pass"] --> B["Loss Calculation"]
    B --> C["Backward Pass"]
    C --> D["Gradients Accumulated"]
    D --> E["Optimizer Updates Parameters"]
    E --> F["zero_grad()"]
    F --> A
```

> [!warning] Important  
> Always manage gradients carefully during training. Otherwise, gradients from previous iterations may affect subsequent parameter updates.

## 6. Disabling Gradient Tracking

Gradient tracking is unnecessary in situations where gradients are not required, such as inference.

Disabling gradient tracking:

- Reduces memory consumption.
    
- Avoids unnecessary computation.
    
- Can improve execution efficiency.
    

PyTorch provides three methods.

### 6.1 `requires_grad_(False)`

Disables gradient tracking for an existing tensor.

```
import torch

x = torch.tensor(2.0, requires_grad=True)

x.requires_grad_(False)

print(x.requires_grad)
```

Output:

```
False
```

### 6.2 `detach()`

Creates a new tensor detached from the current computational graph.

```
x = torch.tensor(2.0, requires_grad=True)

y = x ** 2

z = y.detach()

print(z.requires_grad)
```

Output:

```
False
```

**Important:** `detach()` does not modify the original tensor's `requires_grad` setting. The detached tensor shares storage with the original tensor.

### 6.3 `torch.no_grad()`

A context manager that temporarily disables gradient tracking for operations inside its block.

```
x = torch.tensor(2.0, requires_grad=True)

with torch.no_grad():
    y = x ** 2

print(y.requires_grad)
```

Output:

```
False
```

### 6.4 Comparison of Gradient Disabling Methods

|Method|Function|
|---|---|
|`requires_grad_(False)`|Disables tracking on an existing tensor.|
|`detach()`|Creates a tensor disconnected from the current graph.|
|`torch.no_grad()`|Temporarily disables gradient tracking within a code block.|

**Typical Use Cases:**

|Situation|Recommended Method|
|---|---|
|A tensor should no longer require gradients|`requires_grad_(False)`|
|Separate a tensor from its computation graph|`detach()`|
|Model inference or evaluation computations|`torch.no_grad()`|

### 6.5 Gradient Tracking Workflow

```mermaid
flowchart TD
    A["Tensor Operations"] --> B{"Gradient Tracking Required?"}
    B -->|Yes| C["Build Computational Graph"]
    C --> D["Calculate Gradients"]
    B -->|No| E["Disable Tracking"]
    E --> F["Perform Computation"]
    D --> G["Training"]
    F --> H["Inference"]
```

## 7. Complete Autograd Training Cycle

Autograd is a central part of neural network training.

```mermaid
stateDiagram-v2
    [*] --> ForwardPass
    ForwardPass --> LossCalculation
    LossCalculation --> BackwardPass
    BackwardPass --> GradientCalculation
    GradientCalculation --> ParameterUpdate
    ParameterUpdate --> ClearGradients
    ClearGradients --> ForwardPass
    ClearGradients --> [*]
```

The complete process:

1. **Forward Pass:** Calculate model predictions.
    
2. **Loss Calculation:** Calculate prediction error.
    
3. **Backward Pass:** Call `loss.backward()`.
    
4. **Gradient Calculation:** Autograd calculates parameter gradients.
    
5. **Parameter Update:** Optimizer updates weights and biases.
    
6. **Clear Gradients:** Reset gradients before the next iteration.