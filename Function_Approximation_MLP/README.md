# Non-Linear Function Approximation MLP

This repository demonstrates the use of a Multilayer Perceptron (MLP) to approximate the non-linear function: 
$h(x) = 0.25x^2\sin(x)$

## Overview
The network uses a single hidden layer with `tanh` activation and a linear output layer. It is trained using Gradient Descent with backpropagation to minimize the Mean Squared Error (MSE).

## Key Concepts
- **Curve Fitting:** Approximating continuous functions using neural networks.
- **Backpropagation:** Manually derived and implemented weight updates.
- **Hyperparameter Analysis:** The code systematically tests different learning rates, hidden layer sizes, and dataset sizes to find the optimal configuration.
- **Early Stopping:** Implemented to prevent overfitting during training.

## Files
- `model.py`: The main script that trains the networks, runs experiments across different hyperparameters, and visualizes the learning curves and final approximations.
- `report.pdf`: Comprehensive report detailing the mathematical background and experimental findings.

## Usage
Run the script to execute the experiments and generate the plots:
```bash
python model.py
```
