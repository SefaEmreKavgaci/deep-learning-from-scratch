# Linear Binary Classifier

This project contains a fundamental implementation of the Perceptron algorithm to classify linearly separable 2D data points.

## Overview
The algorithm initializes a random decision boundary and iteratively updates its weights based on misclassifications, demonstrating the core principles of linear classifiers and gradient descent.

## Features
- **Data Generation:** Automatically generates random points and an actual decision boundary.
- **Perceptron Learning Algorithm:** Custom implementation of weight updates using a step function.
- **Visualization:** Uses Matplotlib to plot the initial data distribution, the true decision boundary, the learned boundary, and the convergence curve (misclassifications vs. epochs).
- **Hyperparameter Testing:** Tests the algorithm with different dataset sizes (100 and 500 points) and varying learning rates (1, 10, 0.1).

## Files
- `model.py`: Contains the complete code for data generation, training, and plotting.
- `report.pdf`: Report containing analysis of the decision boundaries and convergence properties.

## Usage
Run the script to observe the training process and view the generated plots:
```bash
python model.py
```
