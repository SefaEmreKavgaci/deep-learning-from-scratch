# Digit Recognition MLP Engine

This project features a 2-Layer Multilayer Perceptron (MLP) built from scratch to classify handwritten digits from the MNIST dataset. The engine allows for deep experimentation with different network configurations and learning strategies.

## Features
- **Custom MLP:** Implemented using NumPy without deep learning libraries.
- **Activation Functions:** Supports `tanh` and `ReLU` for hidden layers.
- **Training Modes:** Online (Stochastic Gradient Descent) and Mini-batch Gradient Descent.
- **Weight Initialization:** Options for Uniform and Gaussian initializations.
- **Metrics Tracking:** Computes per-class accuracy and tracks inference time.

## Files
- `model.py`: Source code for data loading, network architecture, backpropagation, and experiment execution.
- `report.pdf`: Analysis of hyperparameter tuning, convergence speeds, and overall performance.

## Usage
Ensure the MNIST dataset files are in the same directory, then run:
```bash
python model.py
```
