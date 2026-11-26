
# Introduction to Tensors in PyTorch

> [!abstract] Core Concept  
> **A Tensor** is a multi-dimensional data structure used to store and manipulate numerical data. It is the fundamental building block of deep learning frameworks such as PyTorch.

## 1. What are Tensors?

A **Tensor** is a generalization of scalars, vectors and matrices to multiple dimensions.

- Stores numerical data.
    
- Supports mathematical operations efficiently.
    
- Can be processed using CPUs and GPUs.
    
- Used to represent input data, model parameters and intermediate computations in neural networks.
    

**Examples:** Numbers, vectors, matrices, images, batches of images and videos.

## 2. Dimensions of Tensors

Tensor dimensionality refers to the number of axes (dimensions) in a tensor.

| Dimension | Tensor Type | Example                    | Shape               |
| --------- | ----------- | -------------------------- | ------------------- |
| **0D**    | Scalar      | Single number (loss value) | `()`                |
| **1D**    | Vector      | List of numbers            | `(5,)`              |
| **2D**    | Matrix      | Rows and columns           | `(3, 3)`            |
| **3D**    | 3D Tensor   | RGB image                  | `(256, 256, 3)`     |
| **4D**    | 4D Tensor   | Batch of RGB images        | `(32, 256, 256, 3)` |
| **5D**    | 5D Tensor   | Batch of videos            | `(B, F, H, W, C)`   |

_B = Batch size, F = Number of frames, H = Height, W = Width, C = Channels._

> [!important] Important  
> Tensor shape depends on the data representation and framework conventions. PyTorch image tensors commonly use **(C, H, W)** and batches use **(B, C, H, W)** rather than channel-last format.

### 2.1 Visual Representation

```mermaid
flowchart TD
    A["0D: Scalar"] --> B["1D: Vector"]
    B --> C["2D: Matrix"]
    C --> D["3D: Image Tensor"]
    D --> E["4D: Batch of Images"]
    E --> F["5D: Batch of Videos"]
```





### 2.2 Examples of Tensor Dimensions

**0D – Scalar**

```
5
```

A single numerical value.

**1D – Vector**

```
[1, 2, 3, 4, 5]
```

A collection of numerical values along one axis.

**2D – Matrix**

```
[[1, 2, 3],
 [4, 5, 6],
 [7, 8, 9]]
```

Data arranged in rows and columns.

**3D – Image Tensor**

An RGB image contains three colour channels:

- Red (R)
    
- Green (G)
    
- Blue (B)
    

Example shape: `(256, 256, 3)`.

**4D – Batch of Images**

A collection of multiple images processed together by a neural network.

Example shape: `(32, 256, 256, 3)`.

**5D – Video Tensor**

A video consists of multiple frames, where each frame is an image.

Example shape: `(B, F, H, W, C)`.

## 3. Why are Tensors Useful?

Tensors are essential in deep learning for three major reasons:

### 3.1 Efficient Mathematical Operations

Tensors support optimized mathematical operations such as:

- Addition and subtraction.
    
- Multiplication.
    
- Matrix multiplication.
    
- Dot products.
    

These operations are fundamental to neural network computations.

### 3.2 Representing Real-World Data

Tensors can represent different forms of data:

|Data|Tensor Representation|
|---|---|
|Images|Pixel values|
|Text|Numerical token representations|
|Audio|Numerical signal values|
|Video|Sequence of image frames|

### 3.3 Hardware Acceleration

Tensors can be processed using different hardware devices:

- **CPU:** General-purpose computation.
    
- **GPU:** Parallel computation for large-scale mathematical operations.
    

PyTorch supports GPU acceleration, which can significantly speed up deep learning computations.

```mermaid
flowchart TD
    A["Tensor Data"] --> B["Mathematical Operations"]
    B --> C{"Available Hardware"}
    C --> D["CPU"]
    C --> E["GPU"]
    D --> F["Computed Results"]
    E --> F
```


## 4. Uses of Tensors in Deep Learning

Tensors are used throughout the entire neural network training process.

|Component|Use of Tensors|
|---|---|
|**Input Data**|Store training and testing data.|
|**Weights**|Store learnable model parameters.|
|**Biases**|Store additional learnable parameters.|
|**Forward Pass**|Perform mathematical computations to generate predictions.|
|**Loss Calculation**|Store the calculated loss value.|
|**Backward Pass**|Compute gradients for model parameters.|
|**Optimization**|Update weights and biases using gradients.|

### 4.1 Role in Neural Network Training

```mermaid
stateDiagram-v2
    [*] --> InputTensor

    InputTensor --> ForwardPass
    WeightsBiases --> ForwardPass

    ForwardPass --> Predictions
    Predictions --> LossCalculation
    LossCalculation --> BackwardPass
    BackwardPass --> Gradients
    Gradients --> Optimizer
    Optimizer --> WeightsBiases

    Optimizer --> [*]
```





## 5. Practical Implementation Using PyTorch

---

type: lecture  
course: PyTorch  
topic: Tensor Operations and Manipulation  
aliases:

- PyTorch Tensor Operations
    
- Tensor Creation and Manipulation  
    tags:
    
- pytorch
    
- deep-learning
    
- tensors
    
- numpy
    

---

# PyTorch – Tensor Creation and Manipulation

> [!abstract] Core Concept  
> PyTorch provides built-in functions to create, inspect, manipulate and perform mathematical operations on tensors. These operations form the foundation of deep learning computations.

## 1. Environment Setup

Before working with tensors, import PyTorch and check the installed version and available hardware.

### 1.1 Import PyTorch and Check Version

```
import torch

print(torch.__version__)
```

- `torch.__version__` → Returns the installed PyTorch version.
    

### 1.2 Check GPU Availability

```
print(torch.cuda.is_available())
```

- `True` → CUDA-enabled GPU is available.
    
- `False` → CUDA-enabled GPU is unavailable.
    

### 1.3 Get GPU Name

```
print(torch.cuda.get_device_name(0))
```

Returns the name of the first available CUDA GPU. Call this when a CUDA GPU is available.

## 2. Creating Tensors

PyTorch provides different functions to create tensors depending on the required values and initialization.

### 2.1 `torch.empty()`

Creates a tensor with uninitialized memory.

```
x = torch.empty(2, 3)
print(x)
```

- Creates a tensor of shape `(2, 3)`.
    
- Values may contain arbitrary existing memory data.
    

### 2.2 `torch.zeros()`

Creates a tensor filled with zeros.

```
x = torch.zeros(2, 3)
print(x)
```

### 2.3 `torch.ones()`

Creates a tensor filled with ones.

```
x = torch.ones(2, 3)
print(x)
```

### 2.4 `torch.rand()`

Creates a tensor containing random values uniformly sampled from the interval [0, 1).

```
x = torch.rand(2, 3)
print(x)
```

### 2.5 `torch.manual_seed()`

Sets the random seed to make random number generation reproducible.

```
torch.manual_seed(100)

x = torch.rand(2, 3)
print(x)
```

Running the same code again with the same seed and conditions produces the same random sequence.

### 2.6 `torch.tensor()`

Creates a tensor from a Python list or tuple.

```
x = torch.tensor([1, 2, 3])
print(x)
```

### 2.7 Other Tensor Creation Methods

|Method|Purpose|Example|
|---|---|---|
|`torch.arange()`|Creates values within a specified range using a step size.|`torch.arange(0, 10, 2)`|
|`torch.linspace()`|Creates evenly spaced values between two endpoints.|`torch.linspace(0, 10, 5)`|
|`torch.eye()`|Creates an identity matrix.|`torch.eye(3)`|
|`torch.full()`|Creates a tensor filled with a specified value.|`torch.full((2,3), 7)`|

**Examples:**

```
import torch

a = torch.arange(0, 10, 2)
b = torch.linspace(0, 10, 5)
c = torch.eye(3)
d = torch.full((2, 3), 7)

print(a)
print(b)
print(c)
print(d)
```

### 2.8 Overview of Tensor Creation

```mermaid
flowchart 
    A["Tensor Creation"] --> B["Uninitialized"]
    A --> C["Initialized"]
    A --> D["Custom Values"]

    B --> E["torch.empty()"]

    C --> F["torch.zeros()"]
    C --> G["torch.ones()"]
    C --> H["torch.rand()"]

    D --> I["torch.tensor()"]
    D --> J["torch.arange()"]
    D --> K["torch.linspace()"]
    D --> L["torch.eye()"]
    D --> M["torch.full()"]
```


## 3. Tensor Properties

Tensor properties help inspect the structure and data type of a tensor.

### 3.1 Checking Shape – `x.shape`

Returns the size of the tensor along each dimension.

```
x = torch.rand(2, 3, 4)

print(x.shape)
```

Output:

```
torch.Size([2, 3, 4])
```

### 3.2 Copying the Shape of an Existing Tensor

PyTorch provides `*_like()` methods to create a new tensor with the same shape as an existing tensor.

| Method                | Purpose                                                                                          |
| --------------------- | ------------------------------------------------------------------------------------------------ |
| `torch.empty_like(x)` | Creates an uninitialized tensor with the same shape.                                             |
| `torch.zeros_like(x)` | Creates a tensor filled with zeros.                                                              |
| `torch.ones_like(x)`  | Creates a tensor filled with ones.                                                               |
| `torch.rand_like(x)`  | Creates a tensor with random values. (but in this rand is generates float values but "x" is int) |

**Example:**

```
x = torch.rand(2, 3)

a = torch.empty_like(x)
b = torch.zeros_like(x)
c = torch.ones_like(x)
d = torch.rand_like(x)
```

### 3.3 Data Types (Dtypes)

A tensor's **dtype** specifies the type of values stored in it.

**Check dtype:**

```
x = torch.tensor([1, 2, 3])

print(x.dtype)
```

**Specify dtype during creation:**

```
x = torch.tensor([1, 2, 3], dtype=torch.int32)

print(x.dtype)
```

**Convert dtype using** `**.to()**`**:**

```
x = torch.tensor([1, 2, 3])

y = x.to(torch.float32)

print(y.dtype)
```

Common PyTorch data types:

|Data Type|Description|
|---|---|
|`torch.int32`|32-bit integer|
|`torch.int64`|64-bit integer|
|`torch.float16`|16-bit floating point|
|`torch.float32`|32-bit floating point|
|`torch.float64`|64-bit floating point|
|`torch.bool`|Boolean values|

## 4. Mathematical Operations on Tensors

PyTorch supports mathematical operations directly on tensors.

### 4.1 Basic Arithmetic Operations

|Operation|Symbol|Example|
|---|---|---|
|Addition|`+`|`a + b`|
|Subtraction|`-`|`a - b`|
|Multiplication|`*`|`a * b`|
|Division|`/`|`a / b`|

**Example:**

```
a = torch.tensor([10, 20, 30])
b = torch.tensor([2, 4, 5])

print(a + b)
print(a - b)
print(a * b)
print(a / b)
```

These operations can also be performed between a tensor and a scalar.

```
x = torch.tensor([1, 2, 3])

print(x + 5)
print(x * 2)
```

###### argmax shows the position of max element
### 4.2 Matrix Multiplication – `torch.matmul()`

Performs matrix multiplication between compatible tensors.

```
a = torch.rand(2, 3)
b = torch.rand(3, 2)

c = torch.matmul(a, b)

print(c)
```

**Shape rule:**

[  
(m \times n)(n \times p) = (m \times p)  
]

The inner dimensions must match.

### 4.3 Transpose – `torch.transpose()`

Exchanges two specified dimensions of a tensor.

```
x = torch.rand(2, 3)

y = torch.transpose(x, 0, 1)

print(y.shape)
```

Output:

```
torch.Size([3, 2])
```

### 4.4 Determinant – `torch.det()`

Calculates the determinant of a square matrix.

```
x = torch.tensor([[2., 3.],
                  [1., 4.]])

print(torch.det(x))
```

### 4.5 Inverse – `torch.inverse()`

Calculates the inverse of an invertible square matrix.

```
x = torch.tensor([[2., 1.],
                  [1., 1.]])

print(torch.inverse(x))
```

> [!important] Matrix Operations
> 
> - Matrix multiplication requires compatible dimensions.
>     
> - Determinant and inverse operations require square matrices.
>     
> - A matrix must be non-singular to have an inverse.
>     

## 5. In-place Operations

**In-place operations** directly modify the original tensor instead of creating a separate result tensor.

In PyTorch, many in-place methods are identified by an underscore (`_`) at the end of their names.

**Example:**

```
x = torch.tensor([-1., 2., -3.])

x.relu_()

print(x)
```

Output:

```
tensor([0., 2., 0.])
```

Here, `relu_()` modifies the original tensor.

**Comparison:**

|Normal Operation|In-place Operation|
|---|---|
|`x.add(5)`|`x.add_(5)`|
|`x.mul(2)`|`x.mul_(2)`|
|`x.relu()`|`x.relu_()`|

> [!warning] Important  
> In-place operations modify the original tensor and can interfere with autograd computations. Use them carefully when training neural networks.

## 6. Cloning and Memory Management

### 6.1 `x.clone()`

Creates a new tensor with the same data but a separate memory allocation.

```
x = torch.tensor([1, 2, 3])

y = x.clone()

y[0] = 100

print(x)
print(y)
```

Output:

```
tensor([1, 2, 3])
tensor([100, 2, 3])
```

**Why use cloning?**

- Prevents unintended modification of the original tensor.
    
- Creates an independent copy of tensor data.
    
- Useful when multiple computations require separate tensor copies.
    

> [!important] Clone vs Assignment
> 
> - `y = x` → Both variables reference the same tensor.
>     
> - `y = x.clone()` → Creates a separate tensor with copied data.
>     

## 7. GPU Acceleration in PyTorch

GPUs perform large numbers of mathematical operations in parallel, making them useful for deep learning.

### 7.1 Moving a Tensor to GPU

**Step 1: Select the device.**

```
device = torch.device('cuda')
```

**Step 2: Move the tensor to GPU.**

```
x = torch.rand(2, 3)

x = x.to(device)
```

**Check the device:**

```
print(x.device)
```

### 7.2 CPU vs GPU

|CPU|GPU|
|---|---|
|General-purpose processor.|Parallel-processing processor.|
|Suitable for general computations.|Suitable for large-scale tensor computations.|
|Usually fewer processing cores.|Many parallel processing cores.|
|Can be slower for large matrix operations.|Can significantly accelerate large matrix operations.|

### 7.3 GPU Acceleration Workflow

```mermaid
flowchart TD
    A["Create Tensor"] --> B["Select Device"]
    B --> C{"GPU Available?"}
    C -->|Yes| D["Move Tensor to CUDA"]
    C -->|No| E["Use CPU"]
    D --> F["Perform Computations"]
    E --> F
    F --> G["Get Results"]
```


> [!tip] Performance Observation  
> The instructor demonstrates approximately **30× faster matrix multiplication on GPU** compared with CPU in the demonstrated setup. Actual speedup depends on hardware, tensor size and operation.

## 8. Reshaping and Manipulating Tensors

Reshaping changes the organization or dimensions of a tensor without changing its total number of elements.

### 8.1 `reshape()`

Changes the shape of a tensor while preserving its elements.

```
x = torch.arange(12)

y = x.reshape(3, 4)

print(y)
```

Original shape: `(12,)`

New shape: `(3, 4)`

**Condition:** The total number of elements must remain the same.

[  
\text{Total Elements} = \prod \text{Dimensions}  
]

### 8.2 `flatten()`

Converts a multi-dimensional tensor into a one-dimensional tensor.

```
x = torch.tensor([[1, 2],
                  [3, 4]])

y = x.flatten()

print(y)
```

Output:

```
tensor([1, 2, 3, 4])
```

### 8.3 `permute()`

Rearranges the dimensions of a tensor according to the specified order.

```
x = torch.rand(2, 3, 4)

y = x.permute(2, 0, 1)

print(y.shape)
```

Original shape: `(2, 3, 4)`

New shape: `(4, 2, 3)`

**Use case:** Changing image tensor dimension ordering, such as channel-last to channel-first.

### 8.4 `unsqueeze()`

Adds a new dimension of size 1 at the specified position.

```
x = torch.tensor([1, 2, 3])

y = x.unsqueeze(0)

print(y.shape)
```

Output:

```
torch.Size([1, 3])
```

### 8.5 `squeeze()`

Removes dimensions whose size is 1.

```
x = torch.rand(1, 3, 1, 4)

y = x.squeeze()

print(y.shape)
```

Output:

```
torch.Size([3, 4])
```

### 8.6 Comparison of Reshaping Operations

|Method|Function|
|---|---|
|`reshape()`|Changes tensor dimensions.|
|`flatten()`|Converts all dimensions into one.|
|`permute()`|Rearranges dimension order.|
|`unsqueeze()`|Adds a dimension of size 1.|
|`squeeze()`|Removes dimensions of size 1.|

### 8.7 Tensor Reshaping Workflow

```mermaid
flowchart TD
    A["Original Tensor"] --> B["Reshaping Operations"]
    B --> C["reshape()"]
    B --> D["flatten()"]
    B --> E["permute()"]
    B --> F["unsqueeze()"]
    B --> G["squeeze()"]
    C --> H["Modified Tensor"]
    D --> H
    E --> H
    F --> H
    G --> H
```

## 9. NumPy Integration with PyTorch

PyTorch supports integration with NumPy, allowing tensors and NumPy arrays to work together.

### 9.1 PyTorch Tensor to NumPy Array

Use `.numpy()` to convert a CPU tensor into a NumPy array.

```
import torch

x = torch.tensor([1, 2, 3])

arr = x.numpy()

print(arr)
```

### 9.2 NumPy Array to PyTorch Tensor

Use `torch.from_numpy()` to convert a NumPy array into a PyTorch tensor.

```
import numpy as np
import torch

arr = np.array([1, 2, 3])

x = torch.from_numpy(arr)

print(x)
```

### 9.3 Conversion Workflow

```mermaid
flowchart LR
    A["PyTorch Tensor"] -->|".numpy()"| B["NumPy Array"]
    B -->|"torch.from_numpy()"| A
```


> [!important] Memory Sharing  
> For compatible CPU tensors and NumPy arrays, `.numpy()` and `torch.from_numpy()` share the same underlying memory rather than making an independent copy. Changes to shared data can be visible from both sides.

## 10. Combined Reference – Important PyTorch Methods

| Method                | Purpose                                  |
| --------------------- | ---------------------------------------- |
| `torch.empty()`       | Uninitialized tensor                     |
| `torch.zeros()`       | Tensor filled with zeros                 |
| `torch.ones()`        | Tensor filled with ones                  |
| `torch.rand()`        | Random tensor                            |
| `torch.tensor()`      | Create tensor from data                  |
| `torch.manual_seed()` | Set random seed                          |
| `torch.arange()`      | Generate values with a step              |
| `torch.linspace()`    | Generate evenly spaced values            |
| `torch.eye()`         | Identity matrix                          |
| `torch.full()`        | Fill tensor with a specified value       |
| `torch.empty_like()`  | Uninitialized tensor with matching shape |
| `torch.zeros_like()`  | Zero tensor with matching shape          |
| `torch.ones_like()`   | One tensor with matching shape           |
| `torch.rand_like()`   | Random tensor with matching shape        |
| `torch.matmul()`      | Matrix multiplication                    |
| `torch.transpose()`   | Exchange two dimensions                  |
| `torch.det()`         | Matrix determinant                       |
| `torch.inverse()`     | Matrix inverse                           |
| `x.clone()`           | Clone tensor data                        |
| `x.to()`              | Change device or data type               |
| `x.reshape()`         | Change tensor shape                      |
| `x.flatten()`         | Convert to one dimension                 |
| `x.permute()`         | Rearrange dimensions                     |
| `x.unsqueeze()`       | Add dimension                            |
| `x.squeeze()`         | Remove size-1 dimensions                 |
| `x.numpy()`           | Convert to NumPy array                   |
| `torch.from_numpy()`  | Convert NumPy array to tensor            |


