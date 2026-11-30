
---
# Question Answering System using RNN in PyTorch

> [!abstract] Overview  
> A **Question Answering (QA) System** using a Recurrent Neural Network (RNN) takes a user's question as sequential text input and predicts words from a predefined vocabulary to generate an answer.
> 
> This project demonstrates the fundamentals of NLP with PyTorch, including tokenization, vocabulary creation, word embeddings, RNN architecture, model training, and inference.

## 1. Introduction to Recurrent Neural Networks (RNNs)

A **Recurrent Neural Network (RNN)** is a type of neural network specifically designed to process sequential data.

Unlike traditional feedforward neural networks, RNNs maintain information from previous inputs through a **hidden state**, allowing them to understand sequential relationships.

### 1.1 Feedforward Neural Network vs RNN

|Feedforward Neural Network|Recurrent Neural Network|
|---|---|
|Processes inputs independently|Processes inputs sequentially|
|No internal memory of previous inputs|Maintains information through hidden states|
|Suitable for independent data|Suitable for sequential data|
|No recurrent connections|Contains recurrent connections|

**Applications of RNN:**

- Text generation
    
- Speech recognition
    
- Language modeling
    
- Sequence prediction
    
- Question Answering
    

### 1.2 How RNN Works

An RNN processes a sequence one element at a time.

At every time step, it receives:

1. Current input ((x_t))
    
2. Previous hidden state ((h_{t-1}))
    

It produces:

1. New hidden state ((h_t))
    
2. Output ((y_t))
    

**Hidden state:** Stores information from previous time steps and passes it forward.

**Mathematical representation:**

$$  
h_t = \tanh(W_{xh}x_t + W_{hh}h_{t-1} + b_h)  
$$

$$  
y_t = W_{hy}h_t + b_y  
$$

Where:

- (x_t) = Current input
    
- (h_t) = Current hidden state
    
- (h_{t-1}) = Previous hidden state
    
- (W) = Weight matrices
    
- (b) = Bias terms
    
- (y_t) = Output
    

### 1.3 Unfolding Through Time

An RNN can be visualized as the same network repeated across multiple time steps.

For example, consider the sentence:

`What is machine learning?`

The RNN processes each word sequentially while carrying its hidden state forward.

```mermaid
flowchart LR
    X1["What"] --> R1["RNN Cell 1"]
    X2["is"] --> R2["RNN Cell 2"]
    X3["machine"] --> R3["RNN Cell 3"]
    X4["learning"] --> R4["RNN Cell 4"]

    R1 --> H1["h₁"]
    H1 --> R2
    R2 --> H2["h₂"]
    H2 --> R3
    R3 --> H3["h₃"]
    H3 --> R4
    R4 --> H4["h₄"]

    classDef input fill:#dbeafe,stroke:#2563eb,color:#1e3a8a
    classDef rnn fill:#dcfce7,stroke:#16a34a,color:#14532d
    classDef hidden fill:#fef3c7,stroke:#d97706,color:#78350f

    class X1,X2,X3,X4 input
    class R1,R2,R3,R4 rnn
    class H1,H2,H3,H4 hidden
```

> [!tip] Important  
> The RNN uses the same weights at every time step. The hidden state carries contextual information from earlier words to later words.

## 2. Project Architecture

The objective is to build a simple QA system using a dataset containing question-answer pairs.

The complete process consists of:

1. Dataset preparation
    
2. Tokenization and text cleaning
    
3. Vocabulary creation
    
4. Word embedding
    
5. RNN-based prediction
    
6. Model training
    
7. Answer prediction
    

```mermaid
flowchart TD
    A["Question-Answer Dataset"] --> B["Text Cleaning"]
    B --> C["Tokenization"]
    C --> D["Vocabulary Building"]
    D --> E["Word to Index"]
    E --> F["Embedding Layer"]
    F --> G["RNN Layer"]
    G --> H["Linear Output Layer"]
    H --> I["Predicted Word"]
    I --> J["Answer / I don't know"]

    classDef data fill:#dbeafe,stroke:#2563eb,color:#1e3a8a
    classDef process fill:#dcfce7,stroke:#16a34a,color:#14532d
    classDef output fill:#fef3c7,stroke:#d97706,color:#78350f

    class A data
    class B,C,D,E,F,G,H process
    class I,J output
```

## 3. Dataset Preparation

The project uses a simple dataset containing question-answer pairs.

Example:

|Question|Answer|
|---|---|
|What is AI?|Artificial intelligence|
|What is Python?|Programming language|
|What is ML?|Machine learning|

Before feeding text into the neural network, it must be converted into a numerical representation.

### 3.1 Text Cleaning

Text cleaning prepares raw sentences for tokenization.

Operations include:

- Convert text into lowercase.
    
- Remove punctuation.
    
- Remove unnecessary characters.
    
- Prepare clean text for tokenization.
    

Example:

**Original:**

```
"What is Machine Learning?"
```

**After cleaning:**

```
"what is machine learning"
```

### 3.2 Tokenization

**Tokenization** is the process of splitting a sentence into smaller units called tokens.

Example:

```
Input:  "what is machine learning"

Output: ["what", "is", "machine", "learning"]
```

Each word becomes an individual token that can be mapped to a numerical index.

## 4. Vocabulary Building

An RNN cannot directly understand text. Therefore, every unique word must be mapped to a numerical index.

A **vocabulary** is a dictionary containing unique words and their corresponding numerical indices.

Example:

|Word|Index|
|---|---|
|`<PAD>`|0|
|`<UNK>`|1|
|what|2|
|is|3|
|machine|4|
|learning|5|
|artificial|6|
|intelligence|7|

**Important vocabulary tokens:**

- `<PAD>`: Used for padding sequences to a common length, when required.
    
- `<UNK>`: Represents a word that is not present in the vocabulary.
    

Example:

```
vocab = {
    "what": 0,
    "is": 1,
    "machine": 2,
    "learning": 3,
    "<UNK>": 4
}
```

Converting words into indices:

```
"what is machine learning"

        ↓

[0, 1, 2, 3]
```

> [!warning] Unknown Words  
> During inference, if a user enters a word that is not available in the vocabulary, it is mapped to the `<UNK>` token.

## 5. Embedding Layer

Neural networks cannot directly process textual words. Even numerical word indices do not represent meaningful semantic relationships.

An **Embedding Layer** converts word indices into dense, trainable numerical vectors.

In this project, the embedding dimension is **50**.

### 5.1 How Embedding Works

Suppose the vocabulary contains 324 unique words.

The embedding layer can be represented as:

$$  
Embedding \in \mathbb{R}^{324 \times 50}  
$$

This means:

- 324 rows represent vocabulary words.
    
- 50 columns represent embedding dimensions.
    
- Each word is represented by a 50-dimensional vector.
    

Example:

```
Word: "machine"
Index: 2

        ↓

Embedding Layer

        ↓

[0.21, 0.45, -0.12, ..., 0.36]
```

### 5.2 Embedding Layer in PyTorch

```
import torch.nn as nn

embedding = nn.Embedding(
    num_embeddings=324,
    embedding_dim=50
)
```

|Parameter|Meaning|
|---|---|
|`num_embeddings`|Total vocabulary size|
|`embedding_dim`|Number of dimensions in each word vector|

> [!info] Key Concept  
> Embedding vectors are trainable parameters. The model learns their values during training.

## 6. RNN Architecture

The project uses a simple RNN architecture with three main components.

|Layer|Configuration|Purpose|
|---|---|---|
|Embedding|50 dimensions|Converts word indices into vectors|
|RNN|64 hidden units|Processes sequential information|
|Linear|324 output neurons|Predicts a word from the vocabulary|

### 6.1 Architecture Diagram

```mermaid
flowchart TD
    A["Input Question<br/>Word Indices"] --> B["Embedding Layer<br/>50 Dimensions"]
    B --> C["RNN Layer<br/>64 Hidden Units"]
    C --> D["Linear Layer<br/>324 Output Neurons"]
    D --> E["Logits"]
    E --> F["Softmax"]
    F --> G["Word Probabilities"]
    G --> H["Predicted Answer Word"]

    classDef input fill:#dbeafe,stroke:#2563eb,color:#1e3a8a
    classDef network fill:#dcfce7,stroke:#16a34a,color:#14532d
    classDef output fill:#fef3c7,stroke:#d97706,color:#78350f

    class A input
    class B,C,D network
    class E,F,G,H output
```

### 6.2 Why Not Use nn.Sequential?

In PyTorch, an RNN layer returns two outputs:

1. **Output:** Hidden states for every time step.
    
2. **Hidden:** Final hidden state of the sequence.
    

Therefore, the author uses a manual forward pass instead of directly combining all layers using `nn.Sequential`.

### 6.3 RNN Output Shapes

For an RNN configured with `batch_first=True`:

**Input shape:**

$$  
(B, L, E)  
$$

**Output shape:**

$$  
(B, L, H)  
$$

**Final hidden state shape:**

$$  
(1, B, H)  
$$

Where:

- (B) = Batch size
    
- (L) = Sequence length
    
- (E) = Embedding dimension (50)
    
- (H) = Hidden size (64)
    

For this project:

```
Input:
(B, L, 50)

        ↓

RNN:
64 Hidden Units

        ↓

Output:
(B, L, 64)

Final Hidden:
(1, B, 64)
```

### 6.4 Using squeeze()

The `squeeze()` function removes dimensions of size 1 from a tensor.

Example:

```
x = torch.randn(1, 10, 64)

print(x.shape)
# torch.Size([1, 10, 64])

x = x.squeeze(0)

print(x.shape)
# torch.Size([10, 64])
```

> [!warning] Important  
> `squeeze()` removes all dimensions of size 1 if no dimension is specified. Prefer `squeeze(dim)` when you want to remove a particular dimension and avoid accidentally removing the batch dimension.

## 7. Model Training

After preparing the dataset and defining the architecture, the model is trained using a loss function and an optimizer.

### 7.1 Cross-Entropy Loss

**Cross-Entropy Loss** measures the difference between the predicted class distribution and the actual target class.

In this project, the model predicts one word from the vocabulary.

```
criterion = nn.CrossEntropyLoss()
```

Mathematical representation:

$$  
L = -\log(P_{\text{correct}})  
$$

Where:

- (L) = Loss
    
- (P_{\text{correct}}) = Predicted probability of the correct target word
    

### 7.2 Adam Optimizer

The **Adam optimizer** updates the model's trainable parameters to minimize the loss.

```
optimizer = torch.optim.Adam(
    model.parameters(),
    lr=0.001
)
```

### 7.3 Training Process

```mermaid
flowchart TD
    A["Question-Answer Data"] --> B["Forward Pass"]
    B --> C["Predicted Logits"]
    C --> D["Calculate Cross-Entropy Loss"]
    D --> E["optimizer.zero_grad()"]
    E --> F["loss.backward()"]
    F --> G["optimizer.step()"]
    G --> H{"More Training Batches?"}
    H -->|Yes| B
    H -->|No| I["Trained Model"]

    classDef data fill:#dbeafe,stroke:#2563eb,color:#1e3a8a
    classDef training fill:#dcfce7,stroke:#16a34a,color:#14532d
    classDef output fill:#fef3c7,stroke:#d97706,color:#78350f

    class A data
    class B,C,D,E,F,G,H training
    class I output
```

**Training steps:**

1. Pass input question through the model.
    
2. Generate predicted logits.
    
3. Calculate loss using Cross-Entropy Loss.
    
4. Clear previously accumulated gradients.
    
5. Calculate gradients using `loss.backward()`.
    
6. Update model parameters using `optimizer.step()`.
    
7. Repeat for subsequent batches and epochs.
    

> [!tip] Important PyTorch Concept  
> `CrossEntropyLoss` expects raw logits, not probabilities. It internally applies the required log-softmax operation.

## 8. Inference and Answer Prediction

After training, the model can predict an answer for a new user question.

### 8.1 Prediction Process

1. Accept a question from the user.
    
2. Convert the question into lowercase and tokenize it.
    
3. Convert tokens into vocabulary indices.
    
4. Map unknown words to `<UNK>`.
    
5. Pass the indices through the embedding layer and RNN.
    
6. Generate output logits.
    
7. Apply Softmax to obtain probabilities.
    
8. Select the word with the highest probability.
    
9. Compare its probability with a predefined threshold.
    

### 8.2 Softmax Function

The model produces logits, which are raw scores for every vocabulary word.

Softmax converts these scores into probabilities.

$$  
P(y_i) = \frac{e^{z_i}}{\sum_{j=1}^{V} e^{z_j}}  
$$

Where:

- (z_i) = Logit for word (i)
    
- (V) = Vocabulary size
    
- (P(y_i)) = Probability of word (i)
    

Example:

|Word|Probability|
|---|---|
|Artificial|0.70|
|Machine|0.20|
|Learning|0.07|
|Python|0.03|

The predicted word is `Artificial` because it has the highest probability.

### 8.3 Confidence Threshold

The project uses a threshold (for example, 0.5) to decide whether to return a predicted word.

```
if confidence > 0.5:
    print(predicted_word)
else:
    print("I don't know")
```

- If the highest probability is greater than 0.5, return the predicted word.
    
- Otherwise, return `"I don't know"`.
    

> [!warning] Limitation  
> A high Softmax probability does not necessarily mean the answer is correct. It only represents the model's confidence relative to its vocabulary predictions. A threshold alone cannot guarantee reliable uncertainty detection.

### 8.4 Inference Workflow

```mermaid
sequenceDiagram
    actor User
    participant QA as QA System
    participant V as Vocabulary
    participant E as Embedding
    participant R as RNN
    participant S as Softmax

    User->>QA: Submit Question
    QA->>V: Tokenize and convert to indices
    V-->>QA: Numerical sequence
    QA->>E: Word indices
    E-->>R: 50D Embedding vectors
    R-->>QA: Output logits
    QA->>S: Apply Softmax
    S-->>QA: Word probabilities
    QA->>QA: Apply confidence threshold
    QA-->>User: Predicted word / I don't know
```

## 9. Important PyTorch Components

|Component|Purpose|
|---|---|
|`nn.Embedding()`|Converts word indices into dense vectors|
|`nn.RNN()`|Processes sequential input|
|`nn.Linear()`|Maps hidden representations to vocabulary scores|
|`nn.CrossEntropyLoss()`|Calculates prediction loss|
|`torch.optim.Adam()`|Updates model parameters|
|`torch.softmax()`|Converts logits into probabilities|
|`tensor.squeeze()`|Removes dimensions of size 1|
|`batch_first=True`|Makes the batch dimension the first input dimension|

## 10. RNN Model Lifecycle

```mermaid
stateDiagram-v2
    [*] --> DatasetPreparation
    DatasetPreparation --> VocabularyCreation
    VocabularyCreation --> ModelBuilding
    ModelBuilding --> Training
    Training --> Trained
    Trained --> Inference
    Inference --> Prediction
    Prediction --> Inference: New Question
    Prediction --> [*]
```

## 11. Limitations of This Basic QA System

- **Limited vocabulary:** The model cannot properly represent words that are not in its vocabulary.
    
- **Dataset dependency:** Its answers depend heavily on the question-answer pairs used during training.
    
- **Context limitations:** A basic RNN may struggle with long-term dependencies.
    
- **Simple prediction:** Predicting individual words does not automatically produce coherent, complete answers.
    
- **Confidence limitations:** Softmax probabilities do not guarantee that a prediction is correct.
    

> [!info] Technical Note  
> This project demonstrates the fundamentals of sequence processing and word prediction. It is a basic educational QA implementation, not a production-grade conversational QA system.

## 12. Complete Concept Map

```mermaid
mindmap
  root((RNN Based QA System))
    NLP Preparation
      Text Cleaning
      Tokenization
      Vocabulary
      Unknown Words
    Word Representation
      Numerical Indices
      Embedding Layer
      50D Vectors
    RNN Architecture
      Input Layer
      Hidden Layer
      Output Layer
      Hidden State
    Training
      Cross Entropy Loss
      Adam Optimizer
      Backpropagation
    Inference
      Logits
      Softmax
      Confidence Threshold
      Answer Prediction
```

## 13. Summary

A basic RNN-based Question Answering System follows this pipeline:

1. Prepare question-answer data.
    
2. Clean and tokenize text.
    
3. Build a vocabulary and map words to indices.
    
4. Convert indices into dense vectors using an embedding layer.
    
5. Process sequential data using an RNN.
    
6. Use a linear layer to predict vocabulary scores.
    
7. Train the model using Cross-Entropy Loss and Adam.
    
8. Apply Softmax during inference to obtain word probabilities.
    
9. Use a confidence threshold to decide whether to return a predicted word or `"I don't know"`.
    

**Core idea:** RNNs use hidden states to retain information from previous time steps, making them suitable for processing sequential text data.