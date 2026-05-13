import numpy as np
import time
import struct
from array import array
import os


class MNISTDataLoader:
    
    def __init__(self, training_images_filepath, training_labels_filepath,
                 test_images_filepath, test_labels_filepath):
        self.training_images_filepath = training_images_filepath
        self.training_labels_filepath = training_labels_filepath
        self.test_images_filepath = test_images_filepath
        self.test_labels_filepath = test_labels_filepath
    
    def read_images_labels(self, images_filepath, labels_filepath):
        # Read labels from binary file
        with open(labels_filepath, 'rb') as file:
            magic, size = struct.unpack(">II", file.read(8))
            if magic != 2049:
                raise ValueError('Magic number mismatch, expected 2049, got {}'.format(magic))
            labels = array("B", file.read())
        
        # Read images from binary file
        with open(images_filepath, 'rb') as file:
            magic, size, rows, cols = struct.unpack(">IIII", file.read(16))
            if magic != 2051:
                raise ValueError('Magic number mismatch, expected 2051, got {}'.format(magic))
            image_data = array("B", file.read())
        
        # Reshape into 28x28 image matrices
        images = []
        for i in range(size):
            img = np.array(image_data[i * rows * cols:(i + 1) * rows * cols])
            img = img.reshape(rows, cols)
            images.append(img)
        
        return np.array(images), np.array(labels)
    
    def load_data(self):
        x_train, y_train = self.read_images_labels(self.training_images_filepath, 
                                                     self.training_labels_filepath)
        x_test, y_test = self.read_images_labels(self.test_images_filepath, 
                                                   self.test_labels_filepath)
        return (x_train, y_train), (x_test, y_test)


def normalize_images(images):
    return images.astype(np.float64) / 255.0


def create_target_vectors(labels):
    # Create binary target vectors: neurons 1-9 for digits 1-9, neuron 10 for digit 0
    num_samples = labels.shape[0]
    targets = np.zeros((num_samples, 10))
    
    for i in range(num_samples):
        label = labels[i]
        if label == 0:
            targets[i, 9] = 1
        else:
            targets[i, label - 1] = 1
    
    return targets


def load_and_preprocess_data():
    
    # Define MNIST file paths
    training_images_filepath = 'train-images-idx3-ubyte'
    training_labels_filepath = 'train-labels-idx1-ubyte'
    test_images_filepath = 't10k-images-idx3-ubyte'
    test_labels_filepath = 't10k-labels-idx1-ubyte'
    
    # Validate file existence
    if not all(os.path.exists(f) for f in [training_images_filepath, training_labels_filepath,
                                             test_images_filepath, test_labels_filepath]):
        raise FileNotFoundError("MNIST data files not found in current directory!")
    
    print("Loading MNIST dataset...")
    mnist_dataloader = MNISTDataLoader(training_images_filepath, training_labels_filepath,
                                       test_images_filepath, test_labels_filepath)
    (x_train, y_train), (x_test, y_test) = mnist_dataloader.load_data()
    
    print("Normalizing pixel values...")
    x_train_norm = normalize_images(x_train)
    x_test_norm = normalize_images(x_test)
    
    print("Creating target vectors...")
    y_train_targets = create_target_vectors(y_train)
    y_test_targets = create_target_vectors(y_test)
    
    print(f"Training set: {x_train_norm.shape[0]} samples")
    print(f"Test set: {x_test_norm.shape[0]} samples")
    print(f"Image shape: {x_train_norm.shape[1]}x{x_train_norm.shape[2]}")
    print(f"Output dimension: {y_train_targets.shape[1]}")
    
    return x_train_norm, y_train_targets, x_test_norm, y_test_targets, y_train, y_test

def convolve2d(image, kernel):
    # Perform 2D convolution using vectorized stride tricks
    img_h, img_w = image.shape
    ker_h, ker_w = kernel.shape
    
    out_h = img_h - ker_h + 1
    out_w = img_w - ker_w + 1
    
    # Create view of all sliding windows
    shape = (out_h, out_w, ker_h, ker_w)
    strides = (image.strides[0], image.strides[1], image.strides[0], image.strides[1])
    windows = np.lib.stride_tricks.as_strided(image, shape=shape, strides=strides)
    
    # Compute convolution via element-wise multiplication and sum
    output = np.einsum('ijkl,kl->ij', windows, kernel)
    
    return output


def conv_layer_forward(input_image, kernels, thresholds=None):
    # Forward pass through convolution layer with optional thresholds
    num_kernels = len(kernels)
    outputs = []
    
    for k in range(num_kernels):
        conv_result = convolve2d(input_image, kernels[k])
        
        # Apply threshold if provided
        if thresholds is not None:
            conv_result = conv_result - thresholds[k]
        
        outputs.append(conv_result)
    
    return outputs


def init_conv_kernels(num_kernels, kernel_size, init_method='uniform', with_threshold=False):
    # Initialize convolution kernels with optional thresholds
    kernels = []
    thresholds = [] if with_threshold else None
    
    for _ in range(num_kernels):
        if init_method == 'uniform':
            kernel = np.random.uniform(-0.01, 0.01, (kernel_size, kernel_size))
            if with_threshold:
                threshold = np.random.uniform(-0.01, 0.01)
        elif init_method == 'gaussian':
            kernel = np.random.normal(0, 0.1, (kernel_size, kernel_size))
            if with_threshold:
                threshold = np.random.normal(0, 0.1)
        else:
            raise ValueError(f"Unknown init method: {init_method}")
        
        kernels.append(kernel)
        if with_threshold:
            thresholds.append(threshold)
    
    return kernels, thresholds

def conv_layer_forward_multi_input(input_images, kernels, thresholds=None):
    # Forward pass with multiple input channels, each kernel applied to each input
    num_inputs = len(input_images)
    num_kernels = len(kernels)
    outputs = []
    
    for i in range(num_inputs):
        for k in range(num_kernels):
            conv_result = convolve2d(input_images[i], kernels[k])
            
            # Apply threshold if provided
            if thresholds is not None:
                conv_result = conv_result - thresholds[k]
            
            outputs.append(conv_result)
    
    return outputs

def average_pooling_2x2(image):
    # Perform 2x2 average pooling with vectorized implementation
    img_h, img_w = image.shape
    out_h = img_h // 2
    out_w = img_w // 2
    
    # Reshape to group 2x2 blocks and compute mean
    reshaped = image.reshape(out_h, 2, out_w, 2)
    output = reshaped.mean(axis=(1, 3))
    
    return output


def pooling_layer_forward(input_images):
    # Forward pass for average pooling layer
    outputs = []
    
    for img in input_images:
        pooled = average_pooling_2x2(img)
        outputs.append(pooled)
    
    return outputs


def sigmoid(v):
    # Clip to avoid overflow
    v = np.clip(v, -500, 500)
    return 1.0 / (1.0 + np.exp(-v))


def sigmoid_derivative(output):
    # Derivative of sigmoid using output values
    return output * (1.0 - output)


def softmax(v):
    # Softmax with numerical stability
    v_shifted = v - np.max(v)
    v_shifted = np.clip(v_shifted, -700, 700)
    exp_v = np.exp(v_shifted)
    return exp_v / (np.sum(exp_v) + 1e-15)


def mse_loss(desired, actual):
    # Mean squared error: E = 0.5 * sum((d - o)^2)
    return 0.5 * np.sum((desired - actual) ** 2)


def cross_entropy_loss(desired, actual):
    # Categorical cross entropy: E = -sum(d * log(o))
    actual_clipped = np.clip(actual, 1e-10, 1.0 - 1e-10)
    return -np.sum(desired * np.log(actual_clipped))


def init_fc_weights(input_size, output_size, init_method='uniform'):
    # Initialize fully connected layer weights and biases
    if init_method == 'uniform':
        weights = np.random.uniform(-0.01, 0.01, (input_size, output_size))
        biases = np.random.uniform(-0.01, 0.01, (output_size,))
    elif init_method == 'gaussian':
        weights = np.random.normal(0, 0.1, (input_size, output_size))
        biases = np.random.normal(0, 0.1, (output_size,))
    else:
        raise ValueError(f"Unknown init method: {init_method}")
    
    return weights, biases


def fc_layer_forward(input_vector, weights, biases, activation='sigmoid'):
    # Forward pass for fully connected layer
    v = np.dot(input_vector, weights) + biases
    
    # Apply activation function
    if activation == 'sigmoid':
        output = sigmoid(v)
    elif activation == 'softmax':
        output = softmax(v)
    else:
        raise ValueError(f"Unknown activation: {activation}")
    
    return v, output


def flatten_feature_maps(feature_maps):
    # Flatten list of 2D feature maps into single 1D vector
    flattened = []
    for fm in feature_maps:
        flattened.extend(fm.flatten())
    return np.array(flattened)


def cnn_forward(image, h1_kernels, h1_thresholds, h3_kernels, h3_thresholds,
                fc_weights, fc_biases, output_activation='sigmoid'):
    # Complete forward pass through 5-layer CNN
    cache = {}
    
    cache['input'] = image
    
    # H1: Convolution layer (28x28 -> 4@24x24)
    h1_outputs = conv_layer_forward(image, h1_kernels, h1_thresholds)
    cache['h1_outputs'] = h1_outputs
    
    # H2: Average pooling layer (4@24x24 -> 4@12x12)
    h2_outputs = pooling_layer_forward(h1_outputs)
    cache['h2_outputs'] = h2_outputs
    
    # H3: Convolution layer (4@12x12 -> 12@8x8)
    h3_outputs = conv_layer_forward_multi_input(h2_outputs, h3_kernels, h3_thresholds)
    cache['h3_outputs'] = h3_outputs
    
    # H4: Average pooling layer (12@8x8 -> 12@4x4)
    h4_outputs = pooling_layer_forward(h3_outputs)
    cache['h4_outputs'] = h4_outputs
    
    # Flatten for fully connected layer
    fc_input = flatten_feature_maps(h4_outputs)
    cache['fc_input'] = fc_input
    
    # H5: Fully connected layer (192 -> 10)
    fc_v, fc_output = fc_layer_forward(fc_input, fc_weights, fc_biases, output_activation)
    cache['fc_v'] = fc_v
    cache['fc_output'] = fc_output
    
    return cache


def predict_digit(output):
    # Convert network output to predicted digit (index 0-8 -> digits 1-9, index 9 -> digit 0)
    max_index = np.argmax(output)
    
    if max_index == 9:
        return 0
    else:
        return max_index + 1


def compute_loss(desired, actual, loss_type='mse'):
    # Compute loss for single sample
    if loss_type == 'mse':
        return mse_loss(desired, actual)
    elif loss_type == 'cross_entropy':
        return cross_entropy_loss(desired, actual)
    else:
        raise ValueError(f"Unknown loss type: {loss_type}")
    
# =====================================================================
# BACKPROPAGATION
# =====================================================================

def fc_layer_backward(delta_output, fc_input, fc_weights, learning_rate):
    # Backward pass for fully connected layer
    # Compute weight and bias gradients
    weight_updates = learning_rate * np.outer(fc_input, delta_output)
    bias_updates = learning_rate * delta_output
    
    # Propagate error backward
    delta_input = np.dot(fc_weights, delta_output)
    
    return delta_input, weight_updates, bias_updates


def compute_output_delta(desired, actual, fc_v, output_activation='sigmoid', loss_type='mse'):
    # Compute error signal for output layer
    if output_activation == 'sigmoid' and loss_type == 'mse':
        error = desired - actual
        delta = error * sigmoid_derivative(actual)
        
    elif output_activation == 'softmax' and loss_type == 'cross_entropy':
        delta = desired - actual
        
    else:
        raise ValueError(f"Unknown combination: {output_activation} + {loss_type}")
    
    return delta


def pooling_layer_backward(delta_outputs, h_outputs_before_pool):
    # Backward pass for average pooling, distributes gradient equally to 2x2 blocks
    delta_inputs = []
    
    for delta, h_out in zip(delta_outputs, h_outputs_before_pool):
        out_h, out_w = h_out.shape
        delta_h, delta_w = delta.shape
        
        # Distribute gradient equally to 4 elements in each 2x2 block
        delta_expanded = np.repeat(np.repeat(delta, 2, axis=0), 2, axis=1) / 4.0
        
        delta_inputs.append(delta_expanded)
    
    return delta_inputs

def scale_gradients(gradients, scale):
    # Scale all gradients by a constant factor
    gradients['fc_weights'] *= scale
    gradients['fc_biases'] *= scale
    
    for k in range(len(gradients['h3_kernels'])):
        gradients['h3_kernels'][k] *= scale
        gradients['h3_thresholds'][k] *= scale
    
    for k in range(len(gradients['h1_kernels'])):
        gradients['h1_kernels'][k] *= scale
        gradients['h1_thresholds'][k] *= scale


def conv_layer_backward_h3(delta_outputs, h2_outputs, h3_kernels, learning_rate):
    # Backward pass for H3 convolution layer with vectorized implementation
    num_inputs = len(h2_outputs)
    num_kernels = len(h3_kernels)
    ker_h, ker_w = h3_kernels[0].shape
    
    # Initialize gradient accumulators
    kernel_updates = [np.zeros_like(k) for k in h3_kernels]
    threshold_updates = [0.0 for _ in range(num_kernels)]
    delta_inputs = [np.zeros_like(h2_outputs[i]) for i in range(num_inputs)]
    
    delta_h, delta_w = delta_outputs[0].shape
    input_h, input_w = h2_outputs[0].shape
    
    # Process each input image
    for i in range(num_inputs):
        input_img = h2_outputs[i]
        
        # Pre-compute sliding windows from input
        shape = (delta_h, delta_w, ker_h, ker_w)
        strides = (input_img.strides[0], input_img.strides[1],
                   input_img.strides[0], input_img.strides[1])
        input_windows = np.lib.stride_tricks.as_strided(input_img, shape=shape, strides=strides)
        
        for k in range(num_kernels):
            output_idx = i * num_kernels + k
            delta = delta_outputs[output_idx]
            kernel = h3_kernels[k]
            
            # Accumulate kernel gradients
            kernel_grad = np.einsum('ij,ijkl->kl', delta, input_windows)
            kernel_updates[k] += learning_rate * kernel_grad
            
            # Accumulate threshold gradients
            threshold_updates[k] += learning_rate * (-np.sum(delta))
            
            # Propagate delta to input using full convolution
            padded_delta = np.pad(delta, ((ker_h-1, ker_h-1), (ker_w-1, ker_w-1)), mode='constant')
            
            shape_full = (input_h, input_w, ker_h, ker_w)
            strides_full = (padded_delta.strides[0], padded_delta.strides[1],
                           padded_delta.strides[0], padded_delta.strides[1])
            delta_windows = np.lib.stride_tricks.as_strided(padded_delta, shape=shape_full, strides=strides_full)
            
            delta_inputs[i] += np.einsum('ijkl,kl->ij', delta_windows, kernel)
    
    return delta_inputs, kernel_updates, threshold_updates


def conv_layer_backward_h1(delta_outputs, input_image, h1_kernels, learning_rate):
    # Backward pass for H1 convolution layer with vectorized implementation
    num_kernels = len(h1_kernels)
    ker_h, ker_w = h1_kernels[0].shape
    
    kernel_updates = []
    threshold_updates = []
    
    # Pre-compute sliding windows from input
    delta_h, delta_w = delta_outputs[0].shape
    shape = (delta_h, delta_w, ker_h, ker_w)
    strides = (input_image.strides[0], input_image.strides[1], 
               input_image.strides[0], input_image.strides[1])
    input_windows = np.lib.stride_tricks.as_strided(input_image, shape=shape, strides=strides)
    
    for k in range(num_kernels):
        delta = delta_outputs[k]
        
        # Compute kernel gradient using einsum
        kernel_grad = np.einsum('ij,ijkl->kl', delta, input_windows)
        kernel_updates.append(learning_rate * kernel_grad)
        
        # Compute threshold gradient
        threshold_updates.append(learning_rate * (-np.sum(delta)))
    
    return kernel_updates, threshold_updates

def cnn_backward(cache, desired, h1_kernels, h1_thresholds, h3_kernels, h3_thresholds,
                 fc_weights, fc_biases, learning_rate, output_activation='sigmoid', loss_type='mse'):
    # Complete backward pass through 5-layer CNN
    gradients = {}
    
    # Extract values from forward pass cache
    actual = cache['fc_output']
    fc_v = cache['fc_v']
    fc_input = cache['fc_input']
    h4_outputs = cache['h4_outputs']
    h3_outputs = cache['h3_outputs']
    h2_outputs = cache['h2_outputs']
    h1_outputs = cache['h1_outputs']
    input_image = cache['input']
    
    # Compute output layer error signal
    delta_output = compute_output_delta(desired, actual, fc_v, output_activation, loss_type)
    
    # FC layer backward (H5)
    delta_fc_input, fc_weight_updates, fc_bias_updates = fc_layer_backward(
        delta_output, fc_input, fc_weights, learning_rate
    )
    gradients['fc_weights'] = fc_weight_updates
    gradients['fc_biases'] = fc_bias_updates
    
    # Reshape delta for H4 outputs (unflatten from 192D to 12x4x4)
    delta_h4_outputs = []
    idx = 0
    for h4_out in h4_outputs:
        size = h4_out.size
        delta_h4 = delta_fc_input[idx:idx+size].reshape(h4_out.shape)
        delta_h4_outputs.append(delta_h4)
        idx += size
    
    # Pooling layer H4 backward
    delta_h3_outputs = pooling_layer_backward(delta_h4_outputs, h3_outputs)
    
    # Conv layer H3 backward
    delta_h2_outputs, h3_kernel_updates, h3_threshold_updates = conv_layer_backward_h3(
        delta_h3_outputs, h2_outputs, h3_kernels, learning_rate
    )
    gradients['h3_kernels'] = h3_kernel_updates
    gradients['h3_thresholds'] = h3_threshold_updates
    
    # Pooling layer H2 backward
    delta_h1_outputs = pooling_layer_backward(delta_h2_outputs, h1_outputs)
    
    # Conv layer H1 backward
    h1_kernel_updates, h1_threshold_updates = conv_layer_backward_h1(
        delta_h1_outputs, input_image, h1_kernels, learning_rate
    )
    gradients['h1_kernels'] = h1_kernel_updates
    gradients['h1_thresholds'] = h1_threshold_updates
    
    return gradients


def apply_gradients(h1_kernels, h1_thresholds, h3_kernels, h3_thresholds,
                    fc_weights, fc_biases, gradients, with_threshold=False):
    # Apply computed gradients to update network weights
    # Update FC layer
    fc_weights += gradients['fc_weights']
    fc_biases += gradients['fc_biases']
    
    # Update H3 kernels
    for k in range(len(h3_kernels)):
        h3_kernels[k] += gradients['h3_kernels'][k]
    
    # Update H3 thresholds if applicable
    if with_threshold and h3_thresholds is not None:
        for k in range(len(h3_thresholds)):
            h3_thresholds[k] += gradients['h3_thresholds'][k]
    
    # Update H1 kernels
    for k in range(len(h1_kernels)):
        h1_kernels[k] += gradients['h1_kernels'][k]
    
    # Update H1 thresholds if applicable
    if with_threshold and h1_thresholds is not None:
        for k in range(len(h1_thresholds)):
            h1_thresholds[k] += gradients['h1_thresholds'][k]
    
    return h1_kernels, h1_thresholds, h3_kernels, h3_thresholds, fc_weights, fc_biases


def accumulate_gradients(total_gradients, new_gradients):
    # Accumulate gradients for batch learning
    if total_gradients is None:
        # Initialize with first sample's gradients
        total_gradients = {
            'fc_weights': new_gradients['fc_weights'].copy(),
            'fc_biases': new_gradients['fc_biases'].copy(),
            'h3_kernels': [k.copy() for k in new_gradients['h3_kernels']],
            'h3_thresholds': [t for t in new_gradients['h3_thresholds']],
            'h1_kernels': [k.copy() for k in new_gradients['h1_kernels']],
            'h1_thresholds': [t for t in new_gradients['h1_thresholds']]
        }
    else:
        # Accumulate subsequent gradients
        total_gradients['fc_weights'] += new_gradients['fc_weights']
        total_gradients['fc_biases'] += new_gradients['fc_biases']
        
        for k in range(len(new_gradients['h3_kernels'])):
            total_gradients['h3_kernels'][k] += new_gradients['h3_kernels'][k]
            total_gradients['h3_thresholds'][k] += new_gradients['h3_thresholds'][k]
        
        for k in range(len(new_gradients['h1_kernels'])):
            total_gradients['h1_kernels'][k] += new_gradients['h1_kernels'][k]
            total_gradients['h1_thresholds'][k] += new_gradients['h1_thresholds'][k]
    
    return total_gradients


def average_gradients(total_gradients, batch_size):
    # Average accumulated gradients by batch size
    total_gradients['fc_weights'] /= batch_size
    total_gradients['fc_biases'] /= batch_size
    
    for k in range(len(total_gradients['h3_kernels'])):
        total_gradients['h3_kernels'][k] /= batch_size
        total_gradients['h3_thresholds'][k] /= batch_size
    
    for k in range(len(total_gradients['h1_kernels'])):
        total_gradients['h1_kernels'][k] /= batch_size
        total_gradients['h1_thresholds'][k] /= batch_size
    
    return total_gradients

# =====================================================================
# CNN CLASS - MAIN NETWORK
# =====================================================================

class CNN:
    # 5-layer CNN for MNIST digit recognition
    # Architecture: Input (28x28) -> H1 (Conv 4@24x24) -> H2 (Pool 4@12x12) -> H3 (Conv 12@8x8) -> H4 (Pool 12@4x4) -> H5 (FC 10)
    
    def __init__(self, output_activation='sigmoid', loss_type='mse',
                 with_threshold=False, init_method='uniform', learning_rate=0.01,
                 random_seed=None):
        # Initialize CNN with specified configuration
        if random_seed is not None:
            np.random.seed(random_seed)
        
        self.output_activation = output_activation
        self.loss_type = loss_type
        self.with_threshold = with_threshold
        self.init_method = init_method
        self.learning_rate = learning_rate
        
        self._initialize_weights()
        
        # Training history
        self.train_errors = []
        self.train_accuracies = []
    
    def _initialize_weights(self):
        # Initialize all network weights
        # H1: 4 kernels of 5x5
        self.h1_kernels, self.h1_thresholds = init_conv_kernels(
            num_kernels=4, kernel_size=5,
            init_method=self.init_method,
            with_threshold=self.with_threshold
        )
        
        # H3: 3 kernels of 5x5
        self.h3_kernels, self.h3_thresholds = init_conv_kernels(
            num_kernels=3, kernel_size=5,
            init_method=self.init_method,
            with_threshold=self.with_threshold
        )
        
        # H5: FC layer (192 -> 10)
        self.fc_weights, self.fc_biases = init_fc_weights(
            input_size=192, output_size=10,
            init_method=self.init_method
        )
    
    def forward(self, image):
        # Forward pass through the network
        return cnn_forward(
            image, self.h1_kernels, self.h1_thresholds,
            self.h3_kernels, self.h3_thresholds,
            self.fc_weights, self.fc_biases,
            self.output_activation
        )
    
    def backward(self, cache, desired):
        # Backward pass through the network
        return cnn_backward(
            cache, desired,
            self.h1_kernels, self.h1_thresholds,
            self.h3_kernels, self.h3_thresholds,
            self.fc_weights, self.fc_biases,
            self.learning_rate, self.output_activation, self.loss_type
        )
    
    def update_weights(self, gradients):
        # Apply gradients to update weights
        apply_gradients(
            self.h1_kernels, self.h1_thresholds,
            self.h3_kernels, self.h3_thresholds,
            self.fc_weights, self.fc_biases,
            gradients, self.with_threshold
        )
    
    def predict(self, image):
        # Predict digit for a single image
        cache = self.forward(image)
        return predict_digit(cache['fc_output'])
    
    def compute_sample_loss(self, desired, actual):
        # Compute loss for a single sample
        return compute_loss(desired, actual, self.loss_type)
    
    def train_online(self, x_train, y_train, epochs=50, learning_rate_decay=None,
                     decay_every=50, verbose=True):
        # Train network using online (stochastic) gradient descent
        num_samples = x_train.shape[0]
        start_time = time.time()
        
        if verbose:
            print(f"\nStarting online training for {epochs} epochs...")
            print(f"Number of training samples: {num_samples}")
            print(f"Output activation: {self.output_activation}")
            print(f"Loss type: {self.loss_type}")
            print(f"With threshold: {self.with_threshold}")
            print(f"Learning rate: {self.learning_rate}")
        
        for epoch in range(epochs):
            epoch_start_time = time.time()
            
            # Shuffle data
            indices = np.random.permutation(num_samples)
            
            epoch_loss = 0.0
            correct = 0
            
            for idx in indices:
                image = x_train[idx]
                target = y_train[idx]
                
                # Forward pass
                cache = self.forward(image)
                output = cache['fc_output']
                
                # Compute loss
                loss = self.compute_sample_loss(target, output)
                epoch_loss += loss
                
                # Check prediction
                pred = predict_digit(output)
                true_label = np.argmax(target)
                if true_label == 9:
                    true_digit = 0
                else:
                    true_digit = true_label + 1
                
                if pred == true_digit:
                    correct += 1
                
                # Backward pass and weight update
                gradients = self.backward(cache, target)
                self.update_weights(gradients)
            
            # Compute epoch statistics
            avg_loss = epoch_loss / num_samples
            accuracy = correct / num_samples * 100
            
            self.train_errors.append(avg_loss)
            self.train_accuracies.append(accuracy)
            
            epoch_time = time.time() - epoch_start_time
            
            if verbose and (epoch + 1) % 1 == 0:
                print(f"Epoch {epoch + 1}/{epochs} - "
                      f"Loss: {avg_loss:.6f} - "
                      f"Accuracy: {accuracy:.2f}% - "
                      f"Time: {epoch_time:.2f}s")
            
            # Learning rate decay
            if learning_rate_decay is not None and (epoch + 1) % decay_every == 0:
                self.learning_rate *= learning_rate_decay
                if verbose:
                    print(f"  Learning rate decayed to: {self.learning_rate:.6f}")
        
        training_time = time.time() - start_time
        
        if verbose:
            print(f"\nTraining completed in {training_time:.2f} seconds")
            print(f"Final loss: {self.train_errors[-1]:.6f}")
            print(f"Final accuracy: {self.train_accuracies[-1]:.2f}%")
        
        return training_time
    
    def train_batch(self, x_train, y_train, epochs=50, batch_size=10,
                    learning_rate_decay=None, decay_every=50, verbose=True):
        # Train network using mini-batch gradient descent
        num_samples = x_train.shape[0]
        start_time = time.time()
        
        if verbose:
            print(f"\nStarting batch training for {epochs} epochs...")
            print(f"Number of training samples: {num_samples}")
            print(f"Batch size: {batch_size}")
            print(f"Output activation: {self.output_activation}")
            print(f"Loss type: {self.loss_type}")
            print(f"With threshold: {self.with_threshold}")
            print(f"Learning rate: {self.learning_rate}")
        
        for epoch in range(epochs):
            epoch_start_time = time.time()
            
            # Shuffle data
            indices = np.random.permutation(num_samples)
            
            epoch_loss = 0.0
            correct = 0
            
            num_batches = int(np.ceil(num_samples / batch_size))
            
            for batch_idx in range(num_batches):
                # Get batch indices
                start_idx = batch_idx * batch_size
                end_idx = min(start_idx + batch_size, num_samples)
                batch_indices = indices[start_idx:end_idx]
                current_batch_size = len(batch_indices)
                
                # Accumulate gradients over batch
                batch_gradients = None
                
                for idx in batch_indices:
                    image = x_train[idx]
                    target = y_train[idx]
                    
                    # Forward pass
                    cache = self.forward(image)
                    output = cache['fc_output']
                    
                    # Compute loss
                    loss = self.compute_sample_loss(target, output)
                    epoch_loss += loss
                    
                    # Check prediction
                    pred = predict_digit(output)
                    true_label = np.argmax(target)
                    if true_label == 9:
                        true_digit = 0
                    else:
                        true_digit = true_label + 1
                    
                    if pred == true_digit:
                        correct += 1
                    
                    # Backward pass
                    gradients = self.backward(cache, target)
                    
                    # Accumulate gradients
                    batch_gradients = accumulate_gradients(batch_gradients, gradients)
                
                # Average gradients over batch
                scale_gradients(batch_gradients, 1.0 / current_batch_size)
                
                # Update weights
                self.update_weights(batch_gradients)
            
            # Compute epoch statistics
            avg_loss = epoch_loss / num_samples
            accuracy = correct / num_samples * 100
            
            self.train_errors.append(avg_loss)
            self.train_accuracies.append(accuracy)
            
            epoch_time = time.time() - epoch_start_time
            
            if verbose and (epoch + 1) % 1 == 0:
                print(f"Epoch {epoch + 1}/{epochs} - "
                      f"Loss: {avg_loss:.6f} - "
                      f"Accuracy: {accuracy:.2f}% - "
                      f"Time: {epoch_time:.2f}s")
            
            # Learning rate decay
            if learning_rate_decay is not None and (epoch + 1) % decay_every == 0:
                self.learning_rate *= learning_rate_decay
                if verbose:
                    print(f"  Learning rate decayed to: {self.learning_rate:.6f}")
        
        training_time = time.time() - start_time
        
        if verbose:
            print(f"\nTraining completed in {training_time:.2f} seconds")
            print(f"Final loss: {self.train_errors[-1]:.6f}")
            print(f"Final accuracy: {self.train_accuracies[-1]:.2f}%")
        
        return training_time
    
    def evaluate(self, x_data, y_data, y_labels, verbose=True):
        # Evaluate network on a dataset
        num_samples = x_data.shape[0]
        total_loss = 0.0
        correct = 0
        
        # Per-class statistics
        class_counts = np.zeros(10, dtype=int)
        class_correct = np.zeros(10, dtype=int)
        class_misclassified = np.zeros(10, dtype=int)
        
        eval_start_time = time.time()
        
        for i in range(num_samples):
            image = x_data[i]
            target = y_data[i]
            true_label = y_labels[i]
            
            # Forward pass
            cache = self.forward(image)
            output = cache['fc_output']
            
            # Compute loss
            loss = self.compute_sample_loss(target, output)
            total_loss += loss
            
            # Predict
            pred = predict_digit(output)
            
            # Update statistics
            class_counts[true_label] += 1
            
            if pred == true_label:
                correct += 1
                class_correct[true_label] += 1
            else:
                class_misclassified[true_label] += 1
        
        eval_time = time.time() - eval_start_time
        
        # Compute metrics
        avg_loss = total_loss / num_samples
        accuracy = correct / num_samples * 100
        inference_time = eval_time / num_samples
        
        results = {
            'num_samples': num_samples,
            'total_loss': total_loss,
            'avg_loss': avg_loss,
            'correct': correct,
            'accuracy': accuracy,
            'class_counts': class_counts,
            'class_correct': class_correct,
            'class_misclassified': class_misclassified,
            'eval_time': eval_time,
            'inference_time': inference_time
        }
        
        if verbose:
            self.print_evaluation(results)
        
        return results
    
    def print_evaluation(self, results, dataset_name="Dataset"):
        # Print evaluation results
        print(f"\n{dataset_name} Evaluation Results:")
        print("-" * 70)
        print(f"Number of samples: {results['num_samples']}")
        print(f"Average loss: {results['avg_loss']:.6f}")
        print(f"Accuracy: {results['accuracy']:.2f}%")
        print(f"Correct predictions: {results['correct']}/{results['num_samples']}")
        print(f"Total evaluation time: {results['eval_time']:.2f}s")
        print(f"Inference time per sample: {results['inference_time']*1000:.4f}ms")
        
        print(f"\nPer-class statistics:")
        print(f"{'Digit':<8} {'Total':<8} {'Correct':<10} {'Misclassified':<15} {'Accuracy':<10}")
        print("-" * 70)
        
        for digit in range(10):
            total = results['class_counts'][digit]
            correct = results['class_correct'][digit]
            misclassified = results['class_misclassified'][digit]
            
            if total > 0:
                class_acc = correct / total * 100
            else:
                class_acc = 0.0
            
            print(f"{digit:<8} {total:<8} {correct:<10} {misclassified:<15} {class_acc:.2f}%")
        
        print("-" * 70)
    
    def get_config_string(self):
        # Return configuration as string
        config = f"Activation: {self.output_activation}, "
        config += f"Loss: {self.loss_type}, "
        config += f"Threshold: {self.with_threshold}"
        return config
    
# =====================================================================
# VISUALIZATION
# =====================================================================

def visualize_layer_outputs(image, cache, save_path=None, title_prefix=""):
    # Visualize outputs of each layer for a given input image
    import matplotlib.pyplot as plt
    
    h1_outputs = cache['h1_outputs']
    h2_outputs = cache['h2_outputs']
    h3_outputs = cache['h3_outputs']
    h4_outputs = cache['h4_outputs']
    
    # Create figure with subplots
    fig = plt.figure(figsize=(16, 12))
    
    # Row 1: Original input
    ax = fig.add_subplot(5, 12, 6)
    ax.imshow(image, cmap='gray')
    ax.set_title('Input (28x28)')
    ax.axis('off')
    
    # Row 2: H1 outputs (4 images)
    for i in range(4):
        ax = fig.add_subplot(5, 12, 12 + 3 + i * 2)
        ax.imshow(h1_outputs[i], cmap='gray')
        ax.set_title(f'H1_{i+1} (24x24)')
        ax.axis('off')
    
    # Row 3: H2 outputs (4 images)
    for i in range(4):
        ax = fig.add_subplot(5, 12, 24 + 3 + i * 2)
        ax.imshow(h2_outputs[i], cmap='gray')
        ax.set_title(f'H2_{i+1} (12x12)')
        ax.axis('off')
    
    # Row 4: H3 outputs (12 images)
    for i in range(12):
        ax = fig.add_subplot(5, 12, 36 + i)
        ax.imshow(h3_outputs[i], cmap='gray')
        ax.set_title(f'H3_{i+1}')
        ax.axis('off')
    
    # Row 5: H4 outputs (12 images)
    for i in range(12):
        ax = fig.add_subplot(5, 12, 48 + i)
        ax.imshow(h4_outputs[i], cmap='gray')
        ax.set_title(f'H4_{i+1}')
        ax.axis('off')
    
    plt.suptitle(f'{title_prefix} Layer Outputs', fontsize=14)
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        plt.close()
        print(f"Saved visualization to {save_path}")
    else:
        plt.show()


def visualize_sample_for_digit(cnn, x_data, y_labels, digit, save_path=None, title_prefix=""):
    # Find a sample of specific digit and visualize its layer outputs
    for i in range(len(y_labels)):
        if y_labels[i] == digit:
            image = x_data[i]
            cache = cnn.forward(image)
            pred = predict_digit(cache['fc_output'])
            
            title = f"{title_prefix} Digit {digit} (Predicted: {pred})"
            visualize_layer_outputs(image, cache, save_path, title)
            return
    
    print(f"Digit {digit} not found in dataset")


def visualize_kernels(cnn, save_path=None):
    # Visualize learned convolution kernels
    import matplotlib.pyplot as plt
    
    fig, axes = plt.subplots(2, 4, figsize=(12, 6))
    
    # H1 kernels (4 x 5x5)
    for i in range(4):
        ax = axes[0, i]
        ax.imshow(cnn.h1_kernels[i], cmap='gray')
        ax.set_title(f'H1 Kernel {i+1}')
        ax.axis('off')
    
    # H3 kernels (3 x 5x5)
    for i in range(3):
        ax = axes[1, i]
        ax.imshow(cnn.h3_kernels[i], cmap='gray')
        ax.set_title(f'H3 Kernel {i+1}')
        ax.axis('off')
    
    # Hide unused subplot
    axes[1, 3].axis('off')
    
    plt.suptitle('Learned Convolution Kernels', fontsize=14)
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        plt.close()
        print(f"Saved kernels visualization to {save_path}")
    else:
        plt.show()


def plot_training_history(cnn, save_path=None, title_prefix=""):
    # Plot training loss and accuracy over epochs
    import matplotlib.pyplot as plt
    
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4))
    
    epochs = range(1, len(cnn.train_errors) + 1)
    
    # Loss plot
    ax1.plot(epochs, cnn.train_errors, 'b-')
    ax1.set_xlabel('Epoch')
    ax1.set_ylabel('Average Loss')
    ax1.set_title('Training Loss')
    ax1.grid(True)
    
    # Accuracy plot
    ax2.plot(epochs, cnn.train_accuracies, 'g-')
    ax2.set_xlabel('Epoch')
    ax2.set_ylabel('Accuracy (%)')
    ax2.set_title('Training Accuracy')
    ax2.grid(True)
    
    plt.suptitle(f'{title_prefix} Training History', fontsize=14)
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        plt.close()
        print(f"Saved training history to {save_path}")
    else:
        plt.show()

# =====================================================================
# MAIN EXECUTION
# =====================================================================

if __name__ == "__main__":
    print("=" * 70)
    print("EEE 443/543 - Assignment #4: CNN for MNIST Digit Recognition")
    print("=" * 70)
    print()
    
    # Load and preprocess data
    x_train, y_train_targets, x_test, y_test_targets, y_train_labels, y_test_labels = load_and_preprocess_data()
    
    print(f"\n*** FULL TRAINING MODE: Using all {x_train.shape[0]} training samples ***\n")
    
    print("\n" + "=" * 70)
    print("NETWORK ARCHITECTURE")
    print("=" * 70)
    print("Input: 28x28 image")
    print("H1: Convolution layer - 4 kernels (5x5) -> 4 @ 24x24")
    print("H2: Average pooling (2x2) -> 4 @ 12x12")
    print("H3: Convolution layer - 3 kernels (5x5) applied to 4 inputs -> 12 @ 8x8")
    print("H4: Average pooling (2x2) -> 12 @ 4x4")
    print("H5: Fully connected layer -> 10 outputs")
    print("=" * 70)
    
    # Define 4 cases as specified in assignment
    cases = [
        {
            'name': 'Case 1: Sigmoid + MSE, No Threshold',
            'output_activation': 'sigmoid',
            'loss_type': 'mse',
            'with_threshold': False,
            'learning_rate': 0.01
        },
        {
            'name': 'Case 2: Sigmoid + MSE, With Threshold',
            'output_activation': 'sigmoid',
            'loss_type': 'mse',
            'with_threshold': True,
            'learning_rate': 0.01
        },
        {
            'name': 'Case 3: Softmax + Cross-Entropy, No Threshold',
            'output_activation': 'softmax',
            'loss_type': 'cross_entropy',
            'with_threshold': False,
            'learning_rate': 0.001
        },
        {
            'name': 'Case 4: Softmax + Cross-Entropy, With Threshold',
            'output_activation': 'softmax',
            'loss_type': 'cross_entropy',
            'with_threshold': True,
            'learning_rate': 0.001
        }
    ]
    
    # Training parameters
    init_method = 'uniform'
    random_seed = 42
    epochs = 50
    learning_rate_decay = 0.9
    decay_every = 10
    
    # Storage for results
    all_cnns = []
    all_results = []
    batch_cnns = []
    batch_results = []
    
    print("\n" + "=" * 70)
    print("PHASE 1: ONLINE LEARNING - ALL 4 CASES")
    print(f"Training samples: {x_train.shape[0]}, Epochs: {epochs}")
    print("=" * 70)
    
    for case_idx, case in enumerate(cases):
        print("\n" + "#" * 70)
        print(f"# CASE {case_idx + 1}: {case['name']}")
        print("#" * 70)
        
        case_learning_rate = case['learning_rate']
        
        cnn = CNN(
            output_activation=case['output_activation'],
            loss_type=case['loss_type'],
            with_threshold=case['with_threshold'],
            init_method=init_method,
            learning_rate=case_learning_rate,
            random_seed=random_seed
        )
        
        training_time = cnn.train_online(
            x_train, y_train_targets,
            epochs=epochs,
            learning_rate_decay=learning_rate_decay,
            decay_every=decay_every,
            verbose=True
        )
        
        print("\nEvaluating on training set...")
        train_results = cnn.evaluate(x_train, y_train_targets, y_train_labels, verbose=True)
        
        print("\nEvaluating on test set...")
        test_results = cnn.evaluate(x_test, y_test_targets, y_test_labels, verbose=True)
        
        all_cnns.append(cnn)
        result = {
            'case': case,
            'case_idx': case_idx,
            'learning_rate': case_learning_rate,
            'training_time': training_time,
            'epochs': epochs,
            'avg_time_per_epoch': training_time / epochs,
            'train_results': train_results,
            'test_results': test_results
        }
        all_results.append(result)
    
    print("\n" + "=" * 70)
    print("PHASE 1 SUMMARY: ONLINE LEARNING RESULTS")
    print("=" * 70)
    print(f"{'Case':<50} {'LR':<8} {'Train Acc':<12} {'Test Acc':<12} {'Time':<10}")
    print("-" * 92)
    
    best_case_idx = 0
    best_test_accuracy = 0
    
    for result in all_results:
        case_name = result['case']['name']
        lr = result['learning_rate']
        train_acc = result['train_results']['accuracy']
        test_acc = result['test_results']['accuracy']
        time_taken = result['training_time']
        
        print(f"{case_name:<50} {lr:<8.4f} {train_acc:<12.2f}% {test_acc:<12.2f}% {time_taken:<10.2f}s")
        
        if test_acc > best_test_accuracy:
            best_test_accuracy = test_acc
            best_case_idx = result['case_idx']
    
    print("-" * 92)
    print(f"\nBest configuration: {cases[best_case_idx]['name']}")
    print(f"Best test accuracy: {best_test_accuracy:.2f}%")
    
    best_case = cases[best_case_idx]
    best_online_result = all_results[best_case_idx]
    
    print("\n" + "=" * 70)
    print("PHASE 2: BATCH LEARNING WITH BEST CONFIGURATION")
    print(f"Configuration: {best_case['name']}")
    print(f"Batch sizes: B=10, B=100")
    print("=" * 70)
    
    batch_sizes = [10, 100]
    
    for batch_size in batch_sizes:
        print("\n" + "#" * 70)
        print(f"# BATCH SIZE: {batch_size}")
        print("#" * 70)
        
        if best_case['output_activation'] == 'softmax':
            batch_learning_rate = best_case['learning_rate'] * min(batch_size, 10)
        else:
            batch_learning_rate = best_case['learning_rate'] * min(batch_size, 10)
        
        print(f"Adjusted learning rate for batch: {batch_learning_rate}")
        
        cnn_batch = CNN(
            output_activation=best_case['output_activation'],
            loss_type=best_case['loss_type'],
            with_threshold=best_case['with_threshold'],
            init_method=init_method,
            learning_rate=batch_learning_rate,
            random_seed=random_seed
        )
        
        training_time_batch = cnn_batch.train_batch(
            x_train, y_train_targets,
            epochs=epochs,
            batch_size=batch_size,
            learning_rate_decay=learning_rate_decay,
            decay_every=decay_every,
            verbose=True
        )
        
        print("\nEvaluating on training set...")
        train_results_batch = cnn_batch.evaluate(x_train, y_train_targets, y_train_labels, verbose=True)
        
        print("\nEvaluating on test set...")
        test_results_batch = cnn_batch.evaluate(x_test, y_test_targets, y_test_labels, verbose=True)
        
        batch_cnns.append(cnn_batch)
        batch_result = {
            'batch_size': batch_size,
            'learning_rate': batch_learning_rate,
            'training_time': training_time_batch,
            'epochs': epochs,
            'avg_time_per_epoch': training_time_batch / epochs,
            'train_results': train_results_batch,
            'test_results': test_results_batch
        }
        batch_results.append(batch_result)
    
    print("\n" + "=" * 70)
    print("FINAL COMPREHENSIVE SUMMARY")
    print("=" * 70)
    
    print("\n" + "-" * 70)
    print("ONLINE LEARNING RESULTS (All 4 Cases)")
    print("-" * 70)
    
    for i, result in enumerate(all_results):
        case = result['case']
        print(f"\nCase {i + 1}: {case['name']}")
        print(f"  Learning rate: {result['learning_rate']}")
        print(f"  Training set:")
        print(f"    Accuracy: {result['train_results']['accuracy']:.2f}%")
        print(f"    Average error: {result['train_results']['avg_loss']:.6f}")
        print(f"  Test set:")
        print(f"    Accuracy: {result['test_results']['accuracy']:.2f}%")
        print(f"    Average error: {result['test_results']['avg_loss']:.6f}")
        print(f"  Timing:")
        print(f"    Total training time: {result['training_time']:.2f}s")
        print(f"    Average time per epoch: {result['avg_time_per_epoch']:.2f}s")
        print(f"    Inference time per sample: {result['test_results']['inference_time']*1000:.4f}ms")
        print(f"  Epochs: {result['epochs']}")
        
        print(f"  Misclassified samples per class (test set):")
        for digit in range(10):
            misclassified = result['test_results']['class_misclassified'][digit]
            total = result['test_results']['class_counts'][digit]
            print(f"    Digit {digit}: {misclassified}/{total} misclassified")
    
    print("\n" + "-" * 70)
    print(f"BEST CONFIGURATION: {best_case['name']}")
    print("-" * 70)
    print(f"Learning rate: {best_online_result['learning_rate']}")
    print(f"Test Accuracy: {best_online_result['test_results']['accuracy']:.2f}%")
    print(f"Training Accuracy: {best_online_result['train_results']['accuracy']:.2f}%")
    
    print("\n" + "-" * 70)
    print("BATCH LEARNING RESULTS (Best Configuration)")
    print("-" * 70)
    
    for result in batch_results:
        print(f"\nBatch Size: {result['batch_size']}")
        print(f"  Learning rate: {result['learning_rate']}")
        print(f"  Training set:")
        print(f"    Accuracy: {result['train_results']['accuracy']:.2f}%")
        print(f"    Average error: {result['train_results']['avg_loss']:.6f}")
        print(f"  Test set:")
        print(f"    Accuracy: {result['test_results']['accuracy']:.2f}%")
        print(f"    Average error: {result['test_results']['avg_loss']:.6f}")
        print(f"  Timing:")
        print(f"    Total training time: {result['training_time']:.2f}s")
        print(f"    Average time per epoch: {result['avg_time_per_epoch']:.2f}s")
        print(f"    Inference time per sample: {result['test_results']['inference_time']*1000:.4f}ms")
        
        print(f"  Misclassified samples per class (test set):")
        for digit in range(10):
            misclassified = result['test_results']['class_misclassified'][digit]
            total = result['test_results']['class_counts'][digit]
            print(f"    Digit {digit}: {misclassified}/{total} misclassified")
    
    print("\n" + "-" * 70)
    print("COMPARISON: ONLINE vs BATCH LEARNING (Best Configuration)")
    print("-" * 70)
    print(f"{'Method':<20} {'Train Acc':<12} {'Test Acc':<12} {'Train Err':<12} {'Test Err':<12} {'Time':<10}")
    print("-" * 78)
    
    print(f"{'Online':<20} "
          f"{best_online_result['train_results']['accuracy']:<12.2f}% "
          f"{best_online_result['test_results']['accuracy']:<12.2f}% "
          f"{best_online_result['train_results']['avg_loss']:<12.6f} "
          f"{best_online_result['test_results']['avg_loss']:<12.6f} "
          f"{best_online_result['training_time']:<10.2f}s")
    
    for result in batch_results:
        method = f"Batch {result['batch_size']}"
        print(f"{method:<20} "
              f"{result['train_results']['accuracy']:<12.2f}% "
              f"{result['test_results']['accuracy']:<12.2f}% "
              f"{result['train_results']['avg_loss']:<12.6f} "
              f"{result['test_results']['avg_loss']:<12.6f} "
              f"{result['training_time']:<10.2f}s")
    
    print("-" * 78)
    
    print("\n" + "=" * 70)
    print("ALL COMPUTATIONS COMPLETED!")
    print("=" * 70)
    
    print("\n" + "=" * 70)
    print("DISPLAYING VISUALIZATIONS")
    print("(Close each figure window to see the next one)")
    print("=" * 70)
    
    import matplotlib.pyplot as plt
    
    digits_to_visualize = [0, 3, 7, 9]
    
    for i, cnn in enumerate(all_cnns):
        digit = digits_to_visualize[i]
        print(f"\nShowing Case {i+1} visualizations...")
        
        visualize_sample_for_digit(
            cnn, x_test, y_test_labels, digit,
            save_path=None,
            title_prefix=f"Case {i + 1}:"
        )
        
        plot_training_history(
            cnn,
            save_path=None,
            title_prefix=f"Case {i + 1}"
        )
        
        visualize_kernels(cnn, save_path=None)
    
    for i, cnn_batch in enumerate(batch_cnns):
        batch_size = batch_sizes[i]
        print(f"\nShowing Batch {batch_size} visualizations...")
        
        visualize_sample_for_digit(
            cnn_batch, x_test, y_test_labels, 5,
            save_path=None,
            title_prefix=f"Batch {batch_size}:"
        )
        
        plot_training_history(
            cnn_batch,
            save_path=None,
            title_prefix=f"Batch {batch_size}"
        )
        
        visualize_kernels(cnn_batch, save_path=None)
    
    print("\n" + "=" * 70)
    print("ALL VISUALIZATIONS DISPLAYED!")
    print("=" * 70)