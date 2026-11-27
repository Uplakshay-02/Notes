---

title: Transfer Learning with VGG16 in PyTorch  
tags:

- Deep-Learning
    
- PyTorch
    
- Transfer-Learning
    
- CNN
    
- VGG16
    
- Computer-Vision
    
- Fashion-MNIST
    

---

# Transfer Learning with VGG16 in PyTorch

> [!abstract] Core Concept  
> **Transfer Learning** is a technique in which a model trained on one task is reused as the starting point for another related task.
> 
> Instead of training a deep learning model from scratch, we reuse knowledge learned by a pretrained model and adapt it to our specific problem.
> 
> In this implementation, we use **VGG16**, pretrained on ImageNet, and adapt it to classify the 10 categories of Fashion-MNIST.

## 1. Introduction to Transfer Learning

Deep learning models generally require:

- Large amounts of training data.
    
- High computational resources.
    
- Significant training time.
    

Training a CNN from scratch can be expensive, especially when the available dataset is small or hardware resources are limited.

**Transfer Learning solves this problem** by reusing the knowledge of an already-trained model.

### 1.1 What is Transfer Learning?

Transfer Learning is a machine learning technique in which knowledge learned from a source task is transferred to a different but related target task.

**Example:**

- Source task: Classifying 1,000 categories of images using ImageNet.
    
- Target task: Classifying 10 categories of clothing using Fashion-MNIST.
    
- Pretrained model: VGG16.
    

Instead of learning everything again, the model uses its existing visual knowledge to solve the new classification problem.

### 1.2 Why Transfer Learning?

|Training from Scratch|Transfer Learning|
|---|---|
|Requires training the entire model|Reuses pretrained weights|
|Requires more training data|Can work well with smaller datasets|
|Computationally expensive|Usually requires less computation|
|Takes more training time|Often trains faster|
|Learns features from the beginning|Starts with already learned features|

> [!success] Main Advantage  
> Transfer Learning reduces training time and computational requirements by reusing features learned from large datasets.

## 2. How Transfer Learning Works

CNNs learn different levels of visual features through their layers.

|CNN Layer|Features Learned|
|---|---|
|Initial layers|Edges, lines and basic patterns|
|Middle layers|Textures, corners and shapes|
|Deeper layers|Complex patterns and object parts|
|Final classification layers|Task-specific class predictions|

The initial convolutional layers learn generic visual features that are useful across many image classification tasks.

Therefore, we can reuse these layers and replace the final classification layers according to our new dataset.

### 2.1 Transfer Learning Concept Map

```mermaid
mindmap
  root((Transfer Learning))
    Pretrained Model
      ImageNet
      VGG16
      Learned Features
    Feature Extraction
      Edges
      Textures
      Shapes
      Patterns
    Model Adaptation
      Freeze Layers
      Replace Classifier
    Target Task
      Fashion MNIST
      10 Classes
    Training
      Train Classifier
      Evaluate Model
```

### 2.2 Transfer Learning Workflow

```mermaid
flowchart TD
    A["Pretrained VGG16"] --> B["Load ImageNet Weights"]
    B --> C["Freeze Feature Extraction Layers"]
    C --> D["Remove Original Classifier"]
    D --> E["Add Custom Classifier"]
    E --> F["Prepare Fashion-MNIST Images"]
    F --> G["Train New Classifier"]
    G --> H["Evaluate on Test Data"]
```

## 3. Understanding VGG16

**VGG16** is a Convolutional Neural Network architecture developed by the Visual Geometry Group at the University of Oxford.

It was trained on the ImageNet dataset, which contains millions of images across 1,000 classes.

### 3.1 VGG16 Architecture

VGG16 consists of:

1. Convolutional layers for feature extraction.
    
2. Max-pooling layers for spatial reduction.
    
3. Fully connected layers for classification.
    

The original VGG16 architecture contains 16 learnable layers:

- 13 convolutional layers.
    
- 3 fully connected layers.
    

It primarily uses 3×3 convolution filters and ReLU activation functions.

<AsyncImage query="VGG16 neural network architecture 13 convolution layers 5 max pooling blocks 3 fully connected layers diagram" aspectRatio="16:9" width="100%" />

### 3.2 VGG16 Architecture Structure

```mermaid
flowchart TD
    A["Input Image: 3 × 224 × 224"] --> B["Block 1: 64, 64"]
    B --> C["Max Pooling"]
    C --> D["Block 2: 128, 128"]
    D --> E["Max Pooling"]
    E --> F["Block 3: 256, 256, 256"]
    F --> G["Max Pooling"]
    G --> H["Block 4: 512, 512, 512"]
    H --> I["Max Pooling"]
    I --> J["Block 5: 512, 512, 512"]
    J --> K["Max Pooling"]
    K --> L["Flatten"]
    L --> M["Fully Connected Layers"]
    M --> N["1000 ImageNet Classes"]
```

> [!info] Important  
> VGG16 expects RGB images with three channels and a spatial size of 224×224 when using the standard ImageNet preprocessing pipeline.

## 4. Implementing Transfer Learning with VGG16

The implementation follows five main steps.

### 4.1 Step 1: Import the Pretrained Model

We use `torchvision.models` to load VGG16 with pretrained ImageNet weights.

```
import torch
import torch.nn as nn
import torchvision.models as models

# Load pretrained VGG16
weights = models.VGG16_Weights.DEFAULT

model = models.vgg16(weights=weights)
```

The pretrained weights contain knowledge learned during ImageNet training.

> [!warning] Version Note  
> Older tutorials often use `pretrained=True`. In modern TorchVision, use `weights=models.VGG16_Weights.DEFAULT` instead.

### 4.2 Step 2: Freeze Feature Extraction Layers

We freeze the convolutional layers so that their pretrained weights are not updated during training.

```
for param in model.features.parameters():
    param.requires_grad = False
```

**What does** `**requires_grad=False**` **mean?**

- Prevents gradient calculation for those parameters.
    
- Prevents the optimizer from updating those parameters.
    
- Preserves the learned ImageNet features.
    



### 4.3 Step 3: Modify the Classifier

The original VGG16 classifier is designed to predict 1,000 ImageNet classes.

Fashion-MNIST contains only 10 classes, so we replace the original classifier with a custom classifier.

```
model.classifier = nn.Sequential(

    nn.Linear(25088, 4096),
    nn.ReLU(),
    nn.Dropout(0.5),

    nn.Linear(4096, 4096),
    nn.ReLU(),
    nn.Dropout(0.5),

    nn.Linear(4096, 10)
)
```

**Why 25088?**

The output of the VGG16 feature extraction section has the shape:

$$  
512 \times 7 \times 7  
$$

Therefore:

$$  
512 \times 7 \times 7 = 25088  
$$

The first fully connected layer accepts 25,088 input features.

The final layer contains 10 neurons because Fashion-MNIST has 10 categories.

> [!info] Classifier Structure
> 
> - Input: 25,088 features.
>     
> - Hidden layer 1: 4,096 neurons.
>     
> - Hidden layer 2: 4,096 neurons.
>     
> - Output: 10 classes.
>     

### 4.4 Step 4: Data Preparation and Transformation

Fashion-MNIST images have the following properties:

|Property|Fashion-MNIST|VGG16 Requirement|
|---|---|---|
|Image type|Grayscale|RGB|
|Channels|1|3|
|Image size|28 × 28|224 × 224|
|Output classes|10|10 after classifier replacement|

Therefore, we need to transform Fashion-MNIST images before passing them to VGG16.

**Required transformations:**

1. Convert the grayscale image into a three-channel image.
    
2. Convert the image into PIL format.
    
3. Resize the image to 256×256.
    
4. Apply center cropping to obtain 224×224.
    
5. Convert the image into a PyTorch tensor.
    
6. Normalize using ImageNet mean and standard deviation.

### **Important transformations**

|Step|Operation|Output shape|
|---|---|---|
|1|Reshape flattened pixels|`(28, 28)`|
|2|Convert to `np.uint8`|`(28, 28)`|
|3|Convert grayscale to 3 channels|`(3, 28, 28)`|
|4|Convert to PIL image|3-channel image|
|5|Resize to 256 × 256|`(3, 256, 256)`|
|6|Center crop to 224 × 224|`(3, 224, 224)`|
|7|`ToTensor()`|Pixel values in `[0, 1]`|
|8|ImageNet normalization|Normalized tensor|

**Image Net normalization:**

$$ \text{Normalized Pixel} = \frac{\text{Pixel Value}-\text{Mean}}{\text{Standard Deviation}} $$

- Mean: `[0.485, 0.456, 0.406]`
    
- Standard deviation: `[0.229, 0.224, 0.225]`
    

Final output

`(3, 224, 224)` — the input shape expected by pretrained VGG16 for a single image.

**One important distinction:** `ToTensor()` converts pixel values from the 0–255 range into the 0–1 range. `Normalize()` then standardizes those values using ImageNet statistics.

#### A. Convert Grayscale to RGB

VGG16 expects three input channels, whereas Fashion-MNIST contains one channel.

We can convert a grayscale image into three channels by repeating its channel.

```
transforms.Grayscale(num_output_channels=3)
```

This produces three identical channels from the original grayscale image.

#### B. Resize the Image

```
transforms.Resize((256, 256))
```

Resizes the image to 256×256 pixels.

#### C. Center Crop

```
transforms.CenterCrop(224)
```

Extracts a 224×224 region from the center of the resized image.

#### D. Convert to Tensor

```
transforms.ToTensor()
```

Converts the PIL image into a PyTorch tensor and scales pixel values to the range [0, 1].

#### E. Normalize the Image

VGG16 was pretrained using ImageNet normalization values.

```
transforms.Normalize(
    mean=[0.485, 0.456, 0.406],
    std=[0.229, 0.224, 0.225]
)
```

Normalization formula:

$$  
x_{\text{normalized}} =  
\frac{x-\text{mean}}{\text{std}}  
$$

|Channel|Mean|Standard Deviation|
|---|---|---|
|Red|0.485|0.229|
|Green|0.456|0.224|
|Blue|0.406|0.225|

> [!warning] Important  
> The normalization values should match the preprocessing expected by the pretrained weights. ImageNet normalization helps maintain consistency with the data distribution used during pretrained model training.

### 4.5 Complete Transformation Pipeline

```mermaid
flowchart TD
    A["Fashion-MNIST Image"] --> B["Grayscale: 1 Channel"]
    B --> C["Convert to RGB: 3 Channels"]
    C --> D["Convert to PIL Image"]
    D --> E["Resize: 256 × 256"]
    E --> F["Center Crop: 224 × 224"]
    F --> G["Convert to Tensor"]
    G --> H["ImageNet Normalization"]
    H --> I["Input to VGG16"]
```

### 4.6 Step 5: Custom Dataset Class

A custom Dataset class helps apply the required transformations to Fashion-MNIST images.

```
from torch.utils.data import Dataset
from torchvision import datasets, transforms

class FashionMNISTDataset(Dataset):

    def __init__(self, root, train=True, transform=None):

        self.dataset = datasets.FashionMNIST(
            root=root,
            train=train,
            download=True
        )

        self.transform = transform

    def __len__(self):
        return len(self.dataset)

    def __getitem__(self, index):

        image, label = self.dataset[index]

        if self.transform:
            image = self.transform(image)

        return image, label
```

Define the transformations:

```
transform = transforms.Compose([

    transforms.Grayscale(num_output_channels=3),

    transforms.Resize((256, 256)),

    transforms.CenterCrop(224),

    transforms.ToTensor(),

    transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225]
    )
])
```

Create the datasets:

```
train_dataset = FashionMNISTDataset(
    root="./data",
    train=True,
    transform=transform
)

test_dataset = FashionMNISTDataset(
    root="./data",
    train=False,
    transform=transform
)
```

### 4.7 Create DataLoaders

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

The DataLoader divides the dataset into batches and supplies them to the model during training.

## 5. Model Training

After loading the pretrained model, freezing the feature extraction layers, modifying the classifier and preparing the data, we can train the model.

### 5.1 Move Model to GPU

```
device = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

model = model.to(device)
```

This enables GPU acceleration when CUDA is available.

### 5.2 Define Loss Function and Optimizer

```
criterion = nn.CrossEntropyLoss()

optimizer = torch.optim.Adam(
    model.classifier.parameters(),
    lr=0.001
)
```

**Why only** `**model.classifier.parameters()**`**?**

Because the feature extraction layers are frozen. We only need to update the newly added classifier parameters.

### 5.3 Training Loop

```
epochs = 5

for epoch in range(epochs):

    model.train()

    total_loss = 0

    for images, labels in train_loader:

        images = images.to(device)
        labels = labels.to(device)

        # Forward pass
        outputs = model(images)

        # Calculate loss
        loss = criterion(outputs, labels)

        # Backpropagation
        optimizer.zero_grad()
        loss.backward()

        # Update classifier weights
        optimizer.step()

        total_loss += loss.item()

    print(
        f"Epoch [{epoch+1}/{epochs}], "
        f"Loss: {total_loss / len(train_loader):.4f}"
    )
```

### 5.4 Model Evaluation

```
model.eval()

correct = 0
total = 0

with torch.no_grad():

    for images, labels in test_loader:

        images = images.to(device)
        labels = labels.to(device)

        outputs = model(images)

        _, predicted = torch.max(outputs, 1)

        total += labels.size(0)

        correct += (predicted == labels).sum().item()

accuracy = 100 * correct / total

print(f"Test Accuracy: {accuracy:.2f}%")
```

> [!info] Training vs Evaluation
> 
> - `model.train()` enables training behavior.
>     
> - `model.eval()` switches the model to evaluation behavior.
>     
> - `torch.no_grad()` disables gradient calculation during evaluation.
>     
> - `optimizer.step()` updates the trainable classifier parameters.
>     

## 6. Understanding the Complete Model Structure

### 6.1 VGG16 Transfer Learning Architecture

```mermaid
flowchart TD
    A["Fashion-MNIST Image"] --> B["Preprocessing"]
    B --> C["VGG16 Feature Extractor"]
    C --> D["13 Convolutional Layers"]
    D --> E["Extracted Features: 25088"]
    E --> F["Custom Classifier"]
    F --> G["Linear: 4096"]
    G --> H["ReLU + Dropout"]
    H --> I["Linear: 4096"]
    I --> J["ReLU + Dropout"]
    J --> K["Linear: 10"]
    K --> L["Fashion-MNIST Prediction"]

    style C fill:#e8f5e9,stroke:#43a047
    style D fill:#e8f5e9,stroke:#43a047
    style F fill:#fff3e0,stroke:#fb8c00
    style K fill:#e3f2fd,stroke:#1976d2
```

### 6.2 Transfer Learning Class Diagram

```
classDiagram
    class VGG16 {
        +Features features
        +AdaptiveAvgPool2d avgpool
        +Classifier classifier
        +forward(x)
    }

    class Features {
        +Conv2d convolution_layers
        +ReLU activation
        +MaxPool2d pooling
    }

    class CustomClassifier {
        +Linear fc1
        +ReLU relu1
        +Dropout dropout1
        +Linear fc2
        +ReLU relu2
        +Dropout dropout2
        +Linear output
    }

    VGG16 *-- Features : pretrained and frozen
    VGG16 *-- CustomClassifier : replaced and trained
```

### 6.3 Training Sequence Diagram

```
sequenceDiagram
    participant D as DataLoader
    participant P as Preprocessing
    participant V as VGG16 Features
    participant C as Custom Classifier
    participant L as Loss Function
    participant O as Optimizer

    D->>P: Fashion-MNIST image
    P->>V: RGB 224×224 tensor
    V->>V: Extract pretrained features
    V-->>C: Feature vector
    C->>C: Forward pass
    C-->>L: Predicted logits
    D-->>L: Actual labels
    L->>L: Calculate loss
    L->>C: Backpropagate gradients
    C-->>O: Classifier gradients
    O->>C: Update classifier weights
    Note over V: Feature extractor remains frozen
```

## 7. Different Transfer Learning Strategies

There are two commonly used approaches to transfer learning.

### 7.1 Feature Extraction

- Load a pretrained model.
    
- Freeze its feature extraction layers.
    
- Replace its original classifier.
    
- Train only the new classifier.
    

This is the approach demonstrated in the video.

### 7.2 Fine-Tuning

- Load a pretrained model.
    
- Replace its classifier.
    
- Unfreeze some or all pretrained layers.
    
- Train the selected layers on the new dataset using a suitable learning rate.
    

|Feature Extraction|Fine-Tuning|
|---|---|
|Freezes pretrained layers|Unfreezes selected pretrained layers|
|Trains only the new classifier|Trains classifier and selected feature layers|
|Lower computational cost|Higher computational cost|
|Preserves pretrained features|Adapts pretrained features to the target task|

> [!tip] Remember  
> Feature extraction is useful when the target dataset is small or computational resources are limited. Fine-tuning can help when the target dataset is sufficiently large or differs considerably from the original dataset.

## 8. Alternative Pretrained Architectures

VGG16 is not the only architecture available for transfer learning.

Other popular architectures include:

|Model|Key Characteristics|
|---|---|
|VGG16|Simple architecture with 3×3 convolution filters; computationally expensive|
|ResNet|Uses residual connections to train deeper networks|
|Inception|Uses multiple convolution operations at different scales|
|MobileNet|Lightweight architecture designed for efficient computation|

<AsyncImageGroup query={["ResNet residual block architecture diagram","Google Inception network module architecture diagram","MobileNet depthwise separable convolution architecture diagram"]} aspectRatio="5:4" layout="carousel"/>

> [!warning] Resource Consideration  
> VGG16 has a large number of parameters, particularly in its fully connected classifier. It can require significant memory and computation. ResNet and MobileNet may be better alternatives when resources are limited.

## 9. Important PyTorch Concepts

|Concept|Purpose|
|---|---|
|`models.vgg16()`|Loads the VGG16 architecture|
|`weights=VGG16_Weights.DEFAULT`|Loads pretrained ImageNet weights|
|`requires_grad=False`|Freezes model parameters|
|`model.features`|Contains convolutional feature extraction layers|
|`model.classifier`|Contains fully connected classification layers|
|`transforms.Compose()`|Combines multiple image transformations|
|`transforms.Grayscale()`|Converts image channels|
|`transforms.Resize()`|Resizes the image|
|`transforms.CenterCrop()`|Crops the image from the center|
|`transforms.Normalize()`|Normalizes tensor values|
|`torch.optim.Adam()`|Optimizes trainable model parameters|
|`model.eval()`|Switches to evaluation mode|

## 10. Key Terminology

|Term|Definition|
|---|---|
|Transfer Learning|Reusing knowledge from a pretrained model for a related task|
|Pretrained Model|Model already trained on a dataset|
|ImageNet|Large-scale image dataset used to train image classification models|
|VGG16|CNN architecture containing 16 learnable layers|
|Feature Extraction|Learning useful visual patterns from images|
|Freezing Layers|Preventing selected model parameters from being updated|
|Fine-Tuning|Training selected pretrained layers on a new dataset|
|Classifier|Layers responsible for predicting output classes|
|Normalization|Scaling input data using mean and standard deviation|
|`requires_grad`|Controls whether gradients are calculated for a tensor|

> [!summary] Core Understanding  
> Transfer Learning allows us to reuse knowledge from a pretrained model instead of training a CNN from scratch.
> 
> In this experiment:
> 
> 1. VGG16 is loaded with pretrained ImageNet weights.
>     
> 2. Its convolutional feature extraction layers are frozen.
>     
> 3. The original 1,000-class classifier is replaced with a custom 10-class classifier.
>     
> 4. Fashion-MNIST images are converted into RGB 224×224 tensors and normalized using ImageNet statistics.
>     
> 5. The new classifier is trained using Adam while the pretrained feature extractor remains frozen.
>     
> 
> **The main idea:** Reuse previously learned visual features and train only the layers needed for the new classification task.