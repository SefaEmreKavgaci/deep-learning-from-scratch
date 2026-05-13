# CNN Architecture Design

This project implements a 5-Layer Convolutional Neural Network (CNN) from scratch using purely Python and NumPy. The architecture is inspired by LeNet and is designed for digit recognition on the MNIST dataset.

## Features
- **Custom Layers:** Full implementation of 2D Convolution and 2x2 Average Pooling layers.
- **Activations:** Sigmoid and Softmax activations.
- **Loss Functions:** Mean Squared Error (MSE) and Categorical Cross-Entropy.
- **Optimization:** Mini-batch and Online Gradient Descent.
- **No External Frameworks:** Forward and backward passes (backpropagation) are implemented mathematically using vectorized NumPy operations.

## Architecture
- **Input:** 28x28 grayscale image
- **H1:** Convolution layer (4 kernels of 5x5) -> 4 feature maps of 24x24
- **H2:** Average pooling layer (2x2) -> 4 feature maps of 12x12
- **H3:** Convolution layer (3 kernels of 5x5) -> 12 feature maps of 8x8
- **H4:** Average pooling layer (2x2) -> 12 feature maps of 4x4
- **H5:** Fully connected layer (192 input neurons -> 10 output neurons)

## Files
- `model.py`: Contains the complete implementation of the CNN and training logic.
- `report.pdf`: Detailed technical report on the design, mathematical formulation, and experimental results.

## Usage
Run the script to start the training and evaluation process:
```bash
python model.py
```
