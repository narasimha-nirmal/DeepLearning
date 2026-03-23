# Neural Network from Scratch

A fully connected neural network built from the ground up using NumPy — no PyTorch autograd, no Keras. Every layer, loss, and optimizer is hand-coded.

## Problem

Implement a multi-layer neural network for image classification on **Fashion MNIST** (10 clothing categories, 70k 28×28 grayscale images), covering:
- Forward and backward passes
- Multiple activation functions
- Multiple optimizers
- Gradient verification

## What's Implemented

**Layers**
- `Flatten` — reshapes input tensors to 2D
- `FC` (Fully Connected) — affine transformation with weight/bias
- Softmax Cross-Entropy loss and MSE loss

**Activations**
- ReLU, Sigmoid, Tanh, GELU — with closed-form derivatives for backprop

**Optimizers (from scratch)**
- SGD, Adam, RMSprop

**Verification**
- Numerical gradient checking to validate backpropagation correctness

## Dataset

Fashion MNIST — stored in `FashionMNIST/`. Auto-downloaded by torchvision if missing.

## Stack

Python · NumPy · PyTorch (data loading only) · Matplotlib
