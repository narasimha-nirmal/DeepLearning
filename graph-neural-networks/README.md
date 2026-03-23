# Graph Neural Networks: GAT & GCN

From-scratch implementations of two foundational graph neural network architectures evaluated on Open Graph Benchmark (OGB) datasets.

## Problem

1. **Node Classification** — Graph Attention Network (GAT) on `ogbn-arxiv` (citation network)
2. **Graph Classification** — Graph Convolutional Network (GCN) on `ogbg-molhiv` (molecular property prediction)

## What's Implemented

**GAT (Graph Attention Network)**
- Multi-head self-attention over graph edges
- Dynamic attention weights (vs. fixed weights in GCN)
- Node classification pipeline with train/val/test splits

**GCN (Graph Convolutional Network)**
- Graph convolution with self-loops and symmetric normalization
- Aggregation across neighborhoods
- Graph-level readout (mean pooling) for graph classification
- BCEWithLogitsLoss for binary molecular property prediction

## Key Concepts

- Why self-loops matter in graph convolution
- Normalization strategies for stable training
- Pitfalls in GNN evaluation (data leakage, transductive vs. inductive settings)
- Attention vs. uniform aggregation trade-offs

## Dataset

OGB datasets auto-downloaded into `dataset/` on first run.
- `ogbn_arxiv` — 169k nodes, 1.2M edges, 40 subject classes
- `ogbg_molhiv` — 41k molecular graphs, binary HIV inhibition label

## Stack

Python · PyTorch · PyTorch Geometric · OGB · NumPy · Matplotlib
