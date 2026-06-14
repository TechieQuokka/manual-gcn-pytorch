# Graph Convolutional Networks (GCN) from Scratch

A clean, modular implementation of **Graph Convolutional Networks (GCN)** using pure PyTorch. This project implements the Message Passing mechanism through matrix operations, following the mathematical foundations established in the original literature without relying on high-level graph libraries like PyG or DGL.

## Theoretical Background

This implementation is based on the spectral graph convolution proposed by **Kipf & Welling (2017)**. The layer-wise propagation rule is defined as:

$$H^{(l+1)} = \sigma \left( \tilde{D}^{-\frac{1}{2}} \tilde{A} \tilde{D}^{-\frac{1}{2}} H^{(l)} W^{(l)} \right)$$

Where:
- $\tilde{A} = A + I_N$ is the adjacency matrix of the undirected graph $G$ with added self-loops.
- $\tilde{D}_{ii} = \sum_j \tilde{A}_{ij}$ is the diagonal degree matrix.
- $W^{(l)}$ is a layer-specific trainable weight matrix.
- $\sigma(\cdot)$ denotes an activation function (e.g., ReLU).
- $H^{(l)}$ is the matrix of activations in the $l^{th}$ layer; $H^{(0)} = X$ (input features).

The term $\tilde{D}^{-1/2} \tilde{A} \tilde{D}^{-1/2}$ performs **symmetric normalization**, which prevents numerical instabilities (exploding/vanishing gradients) and accounts for the varying degrees of nodes during the neighborhood aggregation process.

## Project Architecture

The repository is structured to separate concerns between model definition, data pipeline, and research workflow:

```text
.
├── core/                # Core GCN logic (Layer and Model definitions)
│   ├── layers.py        # Implementation of the GCN matrix operation
│   └── model.py         # 2-layer GCN architecture
├── data/                # Data loading and preprocessing utilities
│   ├── loader.py        # Cora dataset parsing and normalization
│   └── cora/            # Raw Cora dataset files
├── training/            # Training engine and logic
│   └── trainer.py       # Encapsulated training/validation loops
├── inference/           # Inference interface
│   └── predictor.py     # High-level API for node-wise prediction
├── utils/               # Metrics and visualization tools
├── train.py             # Script for model training and weight serialization
└── predict.py           # Script for evaluation and embedding analysis
```

## Experimental Results (Cora Dataset)

The model was evaluated on the **Cora citation network** (2708 nodes, 5429 edges, 7 classes).

### 1. Training Dynamics
The loss curve demonstrates stable convergence, validating the effectiveness of the symmetric normalization and Xavier initialization.

![Training Loss](training_loss.png)

### 2. Embedding Visualization (t-SNE)
By extracting the output of the first GCN layer, we visualize the learned latent space. The t-SNE plot shows clear clustering of nodes according to their ground-truth labels.

![Node Embeddings](final_embeddings.png)

### 3. Performance Summary
- **Test Accuracy:** **~80.90%**
- **Hardware:** NVIDIA GeForce RTX 3060 (CUDA accelerated)
- **Optimizer:** Adam with $L_2$ Regularization (Weight Decay: $5 \times 10^{-4}$)

## Getting Started

### Installation
Ensure you have Python 3.10+ and the following dependencies:
```bash
pip install torch numpy scipy pandas matplotlib scikit-learn
```

### Execution
To train the model from scratch:
```bash
python train.py
```

To run inference using the saved weights and generate analysis:
```bash
python predict.py
```

## References
- **Kipf, T. N., & Welling, M. (2016).** Semi-Supervised Classification with Graph Convolutional Networks. *arXiv preprint arXiv:1609.02907*. [Link to Paper](https://arxiv.org/abs/1609.02907)
