# Deep Learning — Implementation Projects

Four self-contained deep learning projects covering classical ML clustering, neural network fundamentals, graph neural networks, and recurrent architectures. Every major component is implemented from scratch.

## Projects

| Folder | Topic | Key Algorithms |
|--------|-------|----------------|
| [`kmeans-knn-customer-segmentation/`](kmeans-knn-customer-segmentation/) | Customer Personality Analysis | K-Means, K-Prototypes, KNN, PCA |
| [`neural-network-from-scratch/`](neural-network-from-scratch/) | Image Classification (Fashion MNIST) | FC layers, Backprop, SGD/Adam/RMSprop |
| [`graph-neural-networks/`](graph-neural-networks/) | Node & Graph Classification (OGB) | GAT, GCN, Attention Mechanisms |
| [`rnn-lstm-mnist/`](rnn-lstm-mnist/) | Sequential MNIST Classification | RNN, LSTM, BPTT |

## Quick Start

Each folder is independent. Install dependencies and open the notebook:

```bash
# Example for any project
cd <project-folder>
pip install -r ../requirements.txt   # or see notebook cell 1
jupyter notebook
```

## Dependencies

Core stack across all projects:

- Python 3.10+
- NumPy, Pandas, Matplotlib, Seaborn
- PyTorch 2.x (data loading & GPU acceleration)
- PyTorch Geometric + OGB (graph projects only)
- Scikit-learn (preprocessing utilities)

See [`requirements.txt`](requirements.txt) for pinned versions.

## Structure

```
.
├── kmeans-knn-customer-segmentation/
│   ├── kmeans_knn_customer_segmentation.ipynb
│   ├── marketing_campaign.csv
│   └── README.md
├── neural-network-from-scratch/
│   ├── neural_network_from_scratch.ipynb
│   ├── FashionMNIST/
│   └── README.md
├── graph-neural-networks/
│   ├── graph_neural_networks.ipynb
│   ├── dataset/
│   └── README.md
├── rnn-lstm-mnist/
│   ├── rnn_lstm_mnist.ipynb
│   ├── confusion_matrices.png
│   ├── model_comparison_plots.png
│   └── README.md
└── requirements.txt
```
