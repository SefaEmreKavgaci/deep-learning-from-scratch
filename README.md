# Deep Learning Architecture Implementations (From Scratch)

This repository contains a collection of neural network architectures implemented purely in **Python** and **NumPy**, without the use of high-level deep learning frameworks like TensorFlow or PyTorch.

The goal of these projects is to demonstrate a foundational understanding of deep learning calculus, backpropagation algorithms, and optimization strategies.

## 📂 Project Overview

| Project | Description | Key Tech / Concepts | Performance |
| :--- | :--- | :--- | :--- |
| **01. Linear Binary Classifier** | Perceptron algorithm implementation analyzing decision boundaries and convergence speeds. | Linear Algebra, Learning Rate Analysis | Converged in 6 epochs |
| **02. Non-Linear Func Approx.** | Multilayer Perceptron (MLP) trained to approximate $h(x) = 0.25x^2\sin(x)$. | Backpropagation, Curve Fitting, Gradient Descent | MSE: $8.44 \times 10^{-5}$ |
| **03. MLP Digit Recognition** | A robust MLP engine for MNIST classification comparing activation functions. | ReLU vs Tanh, Batch vs Online Learning | **98.19%** Accuracy |
| **04. CNN Architecture Design** | 5-Layer CNN (LeNet-style) built from scratch with custom Conv2D/Pooling layers. | Convolution, Kernels, Cross-Entropy vs MSE | **92.11%** Accuracy |

## 🛠 Technologies Used

* **Language:** Python 3.x
* **Core Logic:** NumPy (Matrix operations, Vectorization)
* **Visualization:** Matplotlib
* **No DL Frameworks:** All gradients and optimization steps are derived and implemented manually.

## 🚀 Highlights

* **Mathematical Rigor:** Full manual implementation of Forward and Backward Propagation.
* **Optimization:** Implementation of various learning strategies including Learning Rate Decay and Batch Gradient Descent.
* **Analysis:** Detailed technical reports analyzing the impact of hyperparameters (Batch size, Hidden units, Kernel thresholds).

## 📄 Reports

Each sub-directory contains a detailed **Technical Report (PDF)** explaining the methodology, mathematical derivation, and experimental results.