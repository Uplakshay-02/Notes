

---
# PyTorch Dataset & DataLoader

## 1. Problem with Batch Gradient Descent

**Batch Gradient Descent** calculates gradients using the entire training dataset and updates model parameters once per iteration.

**Problems:**

1. **Memory Inefficiency:** Loading the entire dataset into RAM is difficult for large-scale datasets.
    
2. **Slow Convergence:** Parameter updates happen only after processing the complete dataset, making training slower.
    

### Solution: Mini-Batch Gradient Descent

Mini-Batch Gradient Descent divides the dataset into smaller batches and updates model parameters after processing each batch.

**Advantages:**

- Requires less memory.
    
- Performs frequent parameter updates.
    
- More suitable for large datasets.
    
- Supports scalable deep learning pipelines.
    

### Comparison

|Batch Gradient Descent|Mini-Batch Gradient Descent|
|---|---|
|Uses entire dataset|Uses small batches|
|High memory requirement|Lower memory requirement|
|One update per epoch|Multiple updates per epoch|
|Slower for large datasets|More efficient for large datasets|

### Working

```mermaid
flowchart TD
    A["Complete Dataset"] --> B["Divide into Mini-Batches"]
    B --> C["Batch 1"]
    B --> D["Batch 2"]
    B --> E["Batch 3"]
    C --> F["Forward Pass"]
    D --> F
    E --> F
    F --> G["Calculate Loss"]
    G --> H["Backward Pass"]
    H --> I["Update Parameters"]
    I --> J["Next Batch"]
```

> [!info] Important  
> Manual mini-batch implementation becomes difficult for complex tasks like image classification because of data transformations, shuffling, sampling and parallel processing.

---

## 2. Dataset Class

`**Dataset**` is a PyTorch class responsible for loading data and providing access to individual samples.

It defines how data is stored, accessed and retrieved.

**Import:**

```
from torch.utils.data import Dataset
```

### Three Essential Methods

|Method|Purpose|
|---|---|
|`__init__()`|Initializes the dataset and handles loading logic.|
|`__len__()`|Returns the total number of samples.|
|`__getitem__()`|Returns a specific sample using its index.|

### Basic Structure

```
from torch.utils.data import Dataset

class MyDataset(Dataset):

    def __init__(self, features, labels):
        self.features = features
        self.labels = labels

    def __len__(self):
        return len(self.features)

    def __getitem__(self, index):
        return self.features[index], self.labels[index]
```

> [!tip] Remember
> 
> - `__init__()` → Initialize data.
>     
> - `__len__()` → Total samples.
>     
> - `__getitem__()` → Fetch one sample.
>     

---

## 3. DataLoader Class

`**DataLoader**` is a PyTorch utility that loads data from a Dataset and organizes it into mini-batches.

It automates the data-loading process during model training.

**Import:**

```
from torch.utils.data import DataLoader
```

### Main Responsibilities

- **Batching:** Divides samples into batches.
    
- **Shuffling:** Randomizes sample order.
    
- **Sampling:** Controls how samples are selected.
    
- **Parallel Processing:** Uses multiple workers to load data efficiently.
    

### Working

```mermaid
flowchart TD
    A["Dataset"] --> B["DataLoader"]
    B --> C["Fetch Samples"]
    C --> D["Apply Sampling"]
    D --> E["Create Mini-Batches"]
    E --> F["Training Loop"]
    F --> G["Model"]
```

### Creating a DataLoader

```
train_loader = DataLoader(
    dataset,
    batch_size=32,
    shuffle=True
)

for features, labels in train_loader:
    print(features.shape, labels.shape)
```

---

## 🟢 Practical Example: Dataset & DataLoader

Suppose we have a dataset containing **10 samples (indices 0–9)** and we want to divide it into mini-batches of size 2.

### Step 1: Original Dataset

```
dataset = [0, 1, 2, 3, 4, 5, 6, 7, 8, 9]
```

### Step 2: Shuffle the Indices

When `shuffle=True`, DataLoader randomizes the order of dataset indices.

**Example shuffled order:**

```
[4, 6, 1, 3, 7, 8, 2, 0, 9, 5]
```

### Step 3: Divide into Mini-Batches

With `batch_size=2`, samples are grouped into batches of two.

|Batch|Sample Indices|
|---|---|
|Batch 1|[4, 6]|
|Batch 2|[1, 3]|
|Batch 3|[7, 8]|
|Batch 4|[2, 0]|
|Batch 5|[9, 5]|

**Total Batches:**

$$
\text{Number of Batches} = \frac{10}{2} = 5
$$

### Complete Working Diagram

```mermaid
flowchart TD
    A["Original Dataset<br/>Indices: 0–9"] --> B["DataLoader"]
    B --> C["Shuffle Indices"]
    C --> D["4, 6, 1, 3, 7, 8, 2, 0, 9, 5"]
    D --> E["Dataset: __getitem__()"]
    E --> F["Fetch Individual Samples"]
    F --> G["collate_fn"]
    G --> H["Batch 1: [4, 6]"]
    G --> I["Batch 2: [1, 3]"]
    G --> J["Batch 3: [7, 8]"]
    G --> K["Batch 4: [2, 0]"]
    G --> L["Batch 5: [9, 5]"]
    H --> M["Training Loop"]
    I --> M
    J --> M
    K --> M
    L --> M
```

### Internal Working

1. **DataLoader:** Manages the data-loading process.
    
2. **Sampler:** Determines the order of indices.
    
3. **Dataset (**`**__getitem__**`**):** Fetches individual samples using their indices.
    
4. **Collate Function:** Combines individual samples into a batch.
    
5. **Training Loop:** Receives batches for model training.
    

### Complete Runnable Code

```
import torch
from torch.utils.data import Dataset, DataLoader, Sampler

# Custom Dataset
class MyDataset(Dataset):

    def __init__(self):
        self.data = torch.arange(10)

    def __len__(self):
        return len(self.data)

    def __getitem__(self, index):
        return self.data[index]


# Custom Sampler (for demonstration)
class FixedSampler(Sampler):

    def __iter__(self):
        return iter([4, 6, 1, 3, 7, 8, 2, 0, 9, 5])

    def __len__(self):
        return 10


# Create Dataset
dataset = MyDataset()

# Create DataLoader
loader = DataLoader(
    dataset,
    batch_size=2,
    sampler=FixedSampler()
)

# Iterate through batches
for batch in loader:
    print(batch)
```

**Output:**

```
tensor([4, 6])
tensor([1, 3])
tensor([7, 8])
tensor([2, 0])
tensor([9, 5])
```

> [!note] Important  
> The custom sampler is used only to reproduce the exact shuffled order in the example. In normal training, use `shuffle=True` instead of defining a custom sampler.

### Actual Training Workflow

```mermaid
flowchart TD
    A["DataLoader"] --> B["Get Mini-Batch"]
    B --> C["Forward Pass"]
    C --> D["Loss Calculation"]
    D --> E["Backward Pass"]
    E --> F["Optimizer Step"]
    F --> G{"More Batches?"}
    G -->|Yes| B
    G -->|No| H["End of Epoch"]
```

### Key Understanding

- **Dataset** → Fetches individual samples.
    
- **Sampler** → Determines the order of sample indices.
    
- **DataLoader** → Manages batching and data loading.
    
- **collate_fn** → Combines samples into batches.
    
- **Training Loop** → Uses batches to train the model.
## 4. Dataset vs DataLoader

|Dataset|DataLoader|
|---|---|
|Stores and accesses data|Organizes data loading|
|Returns individual samples|Returns batches of samples|
|Implements `__len__()`|Controls batch iteration|
|Implements `__getitem__()`|Handles shuffling and sampling|
|Defines how data is retrieved|Defines how data is delivered|

> [!important] Core Difference  
> **Dataset = What data to load and how to access it.**
> 
> **DataLoader = How to organize and deliver that data in batches.**

---

## 5. Data Transformations

Data transformations modify samples before they are passed to the model.

They can be applied inside the Dataset's `__getitem__()` method.

**Examples:**

- Resizing images.
    
- Converting images into tensors.
    
- Converting or preprocessing text.
    
- Applying other preprocessing operations.
    

### Working

```mermaid
flowchart TD
    A["Raw Data"] --> B["Dataset"]
    B --> C["__getitem__()"]
    C --> D["Apply Transformations"]
    D --> E["Transformed Sample"]
    E --> F["DataLoader"]
    F --> G["Mini-Batch"]
```

---

## 6. Samplers

**Samplers** control the logic used to select dataset indices.

They determine which samples are selected and in what order.

**Examples:**

- Random sampling.
    
- Sequential sampling.
    
- Custom sampling strategies.
    

**Use Case:** Custom samplers are useful when dealing with imbalanced datasets.

### Working

```mermaid
flowchart TD
    A["Dataset Indices"] --> B["Sampler"]
    B --> C["Select Indices"]
    C --> D["DataLoader"]
    D --> E["Mini-Batches"]
```

---

## 7. Collate Function

`**collate_fn**` defines how individual samples are combined into a single batch.

It is particularly useful when samples have different sizes.

**Example: NLP (Variable-Length Sentences)**

Sentences may contain different numbers of words. A custom collate function can pad shorter sentences to create batches of equal length.

### Working

```mermaid
flowchart TD
    A["Individual Samples"] --> B["Collate Function"]
    B --> C["Padding / Batch Processing"]
    C --> D["Combined Batch"]
    D --> E["Model"]
```

---

## 8. Important DataLoader Parameters

|Parameter|Description|
|---|---|
|`batch_size`|Number of samples in each batch.|
|`shuffle`|Randomizes the order of samples.|
|`num_workers`|Number of subprocesses used for data loading.|
|`pin_memory`|Helps optimize CPU-to-GPU data transfer.|
|`drop_last`|Drops the final incomplete batch if its size is smaller than `batch_size`.|
|`collate_fn`|Custom function to combine individual samples into a batch.|
|`sampler`|Controls the order in which dataset indices are selected.|

---

## 9. Complete Data Loading Workflow

The original Breast Cancer classification training pipeline is refactored using PyTorch's Dataset and DataLoader classes.

### Workflow

```mermaid
flowchart TD
    A["Load Dataset"] --> B["Data Preprocessing"]
    B --> C["Train-Test Split"]
    C --> D["Create Training Dataset"]
    C --> E["Create Testing Dataset"]
    D --> F["Training DataLoader"]
    E --> G["Testing DataLoader"]
    F --> H["Training Loop"]
    H --> I["Forward Pass"]
    I --> J["Loss Calculation"]
    J --> K["Backward Pass"]
    K --> L["Optimizer Update"]
    G --> M["Model Evaluation"]
```

**Benefits:**

- Efficient mini-batch training.
    
- Better memory management.
    
- Automatic batching and shuffling.
    
- Easier data preprocessing.
    
- Scalable data-loading pipeline.
    

### Final Code Structure

```
from torch.utils.data import Dataset, DataLoader

# 1. Create Dataset
class MyDataset(Dataset):

    def __init__(self, X, y):
        self.X = X
        self.y = y

    def __len__(self):
        return len(self.X)

    def __getitem__(self, index):
        return self.X[index], self.y[index]


# 2. Create Dataset Objects
train_dataset = MyDataset(X_train, y_train)
test_dataset = MyDataset(X_test, y_test)


# 3. Create DataLoaders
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


# 4. Iterate Through Training Batches
for X_batch, y_batch in train_loader:

    # Forward pass
    y_pred = model(X_batch)

    # Loss calculation
    loss = criterion(y_pred, y_batch)

    # Backward pass
    optimizer.zero_grad()
    loss.backward()

    # Parameter update
    optimizer.step()
```

> [!note] Code Context  
> This is the general training-loop structure. It assumes `X_train`, `y_train`, `X_test`, `y_test`, `model`, `criterion` and `optimizer` have already been defined with compatible tensor shapes and data types.

---

## 10. Overall Concept

```mermaid
flowchart TD
    A["Raw Dataset"] --> B["Dataset Class"]
    B --> C["Data Transformations"]
    C --> D["Sampler"]
    D --> E["DataLoader"]
    E --> F["Collate Function"]
    F --> G["Mini-Batches"]
    G --> H["Neural Network"]
    H --> I["Training / Evaluation"]
```

**Core Understanding:**

- `Dataset` → Access individual data samples.
    
- `DataLoader` → Organize samples into batches.
    
- `Sampler` → Select sample indices.
    
- `collate_fn` → Combine samples into batches.
    
- `Transforms` → Preprocess individual samples.