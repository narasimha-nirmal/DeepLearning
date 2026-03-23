# RNN & LSTM: Sequential MNIST Classification

From-scratch NumPy implementations of a vanilla RNN and an LSTM, trained on MNIST treated as a sequence of pixel rows.

## Problem

Classify handwritten digits (MNIST) by feeding each 28×28 image as a sequence of 28 timesteps (one row at a time), then comparing:
- Vanilla RNN — simple hidden state recurrence
- LSTM — gated cell state with forget, input, and output gates

## What's Implemented

**RNN**
- Hidden state update: `h_t = tanh(W_hh * h_{t-1} + W_xh * x_t + b)`
- Backpropagation Through Time (BPTT)

**LSTM**
- Forget gate, input gate, output gate, cell state
- Full forward and BPTT backward passes

**Analysis**
- Training/validation loss and accuracy curves
- Confusion matrices (RNN vs. LSTM)
- Discussion of vanishing gradients and LSTM's advantage on longer sequences

## Outputs

- `model_comparison_plots.png` — side-by-side training curves
- `confusion_matrices.png` — per-class prediction breakdown

## Stack

Python · NumPy · Matplotlib · Seaborn
