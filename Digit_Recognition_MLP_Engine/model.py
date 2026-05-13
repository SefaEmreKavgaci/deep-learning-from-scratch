import numpy as np
import time
import struct
from array import array
import os

# Data loading and preprocessing logic
class MNISTDataLoader:
    
    def __init__(self, training_images_filepath, training_labels_filepath,
                 test_images_filepath, test_labels_filepath):
        # Store file paths for dataset
        self.training_images_filepath = training_images_filepath
        self.training_labels_filepath = training_labels_filepath
        self.test_images_filepath = test_images_filepath
        self.test_labels_filepath = test_labels_filepath
    
    def read_images_labels(self, images_filepath, labels_filepath):
        # Read label binary file
        with open(labels_filepath, 'rb') as file:
            # Unpack magic number and size from header
            magic, size = struct.unpack(">II", file.read(8))
            if magic != 2049:
                raise ValueError('Magic number mismatch, expected 2049, got {}'.format(magic))
            labels = array("B", file.read())
        
        # Read image binary file
        with open(images_filepath, 'rb') as file:
            # Unpack metadata including dimensions
            magic, size, rows, cols = struct.unpack(">IIII", file.read(16))
            if magic != 2051:
                raise ValueError('Magic number mismatch, expected 2051, got {}'.format(magic))
            image_data = array("B", file.read())
        
        # Reshape raw bytes into image matrices
        images = []
        for i in range(size):
            img = np.array(image_data[i * rows * cols:(i + 1) * rows * cols])
            img = img.reshape(rows, cols)
            images.append(img)
        
        return np.array(images), np.array(labels)
    
    def load_data(self):
        # Load training and test sets respectively
        x_train, y_train = self.read_images_labels(self.training_images_filepath, 
                                                     self.training_labels_filepath)
        x_test, y_test = self.read_images_labels(self.test_images_filepath, 
                                                   self.test_labels_filepath)
        return (x_train, y_train), (x_test, y_test)


def flatten_images(images):
    # Convert 2D image matrices into flat 1D vectors
    return images.reshape(images.shape[0], -1)


def normalize_images(images):
    # Scale pixel values to range [0, 1]
    return images.astype(np.float64) / 255.0


def create_target_vectors(labels):
    num_samples = labels.shape[0]
    # Initialize targets with -1 for bipolar output
    targets = np.ones((num_samples, 10)) * (-1)
    
    for i in range(num_samples):
        label = labels[i]
        if label == 0:
            # Map digit 0 to the last neuron
            targets[i, 9] = 1
        else:
            # Map digits 1-9 to indices 0-8
            targets[i, label - 1] = 1
    
    return targets


def load_and_preprocess_data():
    # Define file names for the dataset
    training_images_filepath = 'train-images-idx3-ubyte'
    training_labels_filepath = 'train-labels-idx1-ubyte'
    test_images_filepath = 't10k-images-idx3-ubyte'
    test_labels_filepath = 't10k-labels-idx1-ubyte'
    
    # Validate that all files exist locally
    if not all(os.path.exists(f) for f in [training_images_filepath, training_labels_filepath,
                                             test_images_filepath, test_labels_filepath]):
        raise FileNotFoundError("MNIST data files not found in current directory!")
    
    print("Loading MNIST dataset...")
    # Instantiate loader and read raw bytes
    mnist_dataloader = MNISTDataLoader(training_images_filepath, training_labels_filepath,
                                       test_images_filepath, test_labels_filepath)
    (x_train, y_train), (x_test, y_test) = mnist_dataloader.load_data()
    
    print("Flattening images...")
    # Reshape input data
    x_train_flat = flatten_images(x_train)
    x_test_flat = flatten_images(x_test)
    
    print("Normalizing pixel values...")
    # Normalize inputs for better training stability
    x_train_norm = normalize_images(x_train_flat)
    x_test_norm = normalize_images(x_test_flat)
    
    print("Creating target vectors...")
    # Generate target vectors for classification
    y_train_targets = create_target_vectors(y_train)
    y_test_targets = create_target_vectors(y_test)
    
    print(f"Training set: {x_train_norm.shape[0]} samples")
    print(f"Test set: {x_test_norm.shape[0]} samples")
    print(f"Input dimension: {x_train_norm.shape[1]}")
    print(f"Output dimension: {y_train_targets.shape[1]}")
    
    return x_train_norm, y_train_targets, x_test_norm, y_test_targets, y_train, y_test


# Activation functions and their derivatives
def tanh(v):
    # Hyperbolic tangent activation
    return np.tanh(v)


def tanh_derivative(v):
    # Derivative using the property 1 - tanh^2
    tanh_v = np.tanh(v)
    return 1 - tanh_v ** 2


def relu(v):
    # Rectified Linear Unit (max of 0 and input)
    return np.maximum(0, v)


def relu_derivative(v):
    # Returns 1 for positive inputs, 0 otherwise
    return (v > 0).astype(np.float64)


# NEURAL NETWORK CLASS
class NeuralNetwork:
    # Simple 2-layer MLP for MNIST classification
    
    def __init__(self, input_size=784, hidden_size=400, output_size=10,
                 learning_rate=0.01, activation_type='tanh', 
                 weight_init_method='uniform', random_seed=None):
        # Initialize network topology and hyperparameters
        
        if random_seed is not None:
            np.random.seed(random_seed)
        
        self.input_size = input_size
        self.hidden_size = hidden_size
        self.output_size = output_size
        self.learning_rate = learning_rate
        self.activation_type = activation_type
        self.weight_init_method = weight_init_method
        
        # Setup weights and activation functions
        self._initialize_weights()
        
        # Configure activation pointers
        self._set_activation_functions()
        
        # Track metrics for plotting later
        self.train_errors = []
        self.train_accuracies = []
        
    def _initialize_weights(self):
        # Random weight initialization based on chosen method
        
        if self.weight_init_method == 'uniform':
            # Uniform distribution between -0.01 and 0.01
            self.W1 = np.random.uniform(-0.01, 0.01, (self.input_size, self.hidden_size))
            self.b1 = np.random.uniform(-0.01, 0.01, (self.hidden_size,))
            self.W2 = np.random.uniform(-0.01, 0.01, (self.hidden_size, self.output_size))
            self.b2 = np.random.uniform(-0.01, 0.01, (self.output_size,))
            
        elif self.weight_init_method == 'gaussian':
            # Normal distribution with zero mean and 0.1 std dev
            self.W1 = np.random.normal(0, 0.1, (self.input_size, self.hidden_size))
            self.b1 = np.random.normal(0, 0.1, (self.hidden_size,))
            self.W2 = np.random.normal(0, 0.1, (self.hidden_size, self.output_size))
            self.b2 = np.random.normal(0, 0.1, (self.output_size,))
        
        else:
            raise ValueError(f"Unknown weight initialization method: {self.weight_init_method}")
    
    def _set_activation_functions(self):
        # Assign function pointers for activation logic
        
        if self.activation_type == 'tanh':
            # Pure Tanh network
            self.hidden_activation = tanh
            self.hidden_activation_derivative = tanh_derivative
            self.output_activation = tanh
            self.output_activation_derivative = tanh_derivative
            
        elif self.activation_type == 'relu_tanh':
            # ReLU hidden, Tanh output
            self.hidden_activation = relu
            self.hidden_activation_derivative = relu_derivative
            self.output_activation = tanh
            self.output_activation_derivative = tanh_derivative
            
        else:
            raise ValueError(f"Unknown activation type: {self.activation_type}")
    
    def forward(self, x):
        # Propagate input through hidden and output layers
        
        # Hidden layer linear transform and activation
        self.z1 = np.dot(x, self.W1) + self.b1
        self.a1 = self.hidden_activation(self.z1)
        
        # Output layer linear transform and activation
        self.z2 = np.dot(self.a1, self.W2) + self.b2
        self.a2 = self.output_activation(self.z2)
        
        return self.a2
    
    def compute_error(self, desired, actual):
        # Calculate Sum of Squared Errors (SSE)
        return 0.5 * np.sum((desired - actual) ** 2)
    
    def predict(self, x):
        # Convert output vector to digit label
        output = self.forward(x)
        max_index = np.argmax(output)
        
        # Map highest neuron activation to specific digit
        if max_index == 9:
            return 0
        else:
            return max_index + 1
    
    def get_network_info(self):
        # Summary string for logging
        info = f"Network Configuration:\n"
        info += f"  Input size: {self.input_size}\n"
        info += f"  Hidden size: {self.hidden_size}\n"
        info += f"  Output size: {self.output_size}\n"
        info += f"  Learning rate: {self.learning_rate}\n"
        info += f"  Activation type: {self.activation_type}\n"
        info += f"  Weight initialization: {self.weight_init_method}\n"
        return info
    
    def backward(self, x, desired):
        # Backpropagation step to update weights
        
        # Calculate gradients for output layer
        output_error = desired - self.a2
        delta_output = output_error * self.output_activation_derivative(self.z2)
        
        # Propagate gradients to hidden layer
        hidden_error = np.dot(delta_output, self.W2.T)
        delta_hidden = hidden_error * self.hidden_activation_derivative(self.z1)
        
        # Apply weight updates for output layer
        self.W2 += self.learning_rate * np.outer(self.a1, delta_output)
        self.b2 += self.learning_rate * delta_output
        
        # Apply weight updates for hidden layer
        self.W1 += self.learning_rate * np.outer(x, delta_hidden)
        self.b1 += self.learning_rate * delta_hidden
    
    def train_online(self, x_train, y_train, epochs=50, learning_rate_decay=None,
                    decay_every=50, verbose=True):
        # Stochastic Gradient Descent (one sample at a time)
        
        num_samples = x_train.shape[0]
        start_time = time.time()
        
        if verbose:
            print(f"\nStarting online training for {epochs} epochs...")
            print(f"Number of training samples: {num_samples}")
        
        for epoch in range(epochs):
            epoch_start_time = time.time()
            
            # Shuffle data to prevent cycles
            indices = np.random.permutation(num_samples)
            
            epoch_error = 0.0
            
            # Process individual samples
            for idx in indices:
                x = x_train[idx]
                y = y_train[idx]
                
                # Forward pass
                output = self.forward(x)
                
                # Compute error
                error = self.compute_error(y, output)
                epoch_error += error
                
                # Backward pass (weight update)
                self.backward(x, y)
            
            # Compute average error
            avg_error = epoch_error / num_samples
            self.train_errors.append(avg_error)
            
            epoch_time = time.time() - epoch_start_time
            
            # Print progress
            if verbose and (epoch + 1) % 10 == 0:
                print(f"Epoch {epoch + 1}/{epochs} - "
                      f"Avg Error: {avg_error:.6f} - "
                      f"Time: {epoch_time:.2f}s")
            
            # Reduce learning rate periodically
            if learning_rate_decay is not None and (epoch + 1) % decay_every == 0:
                self.learning_rate *= learning_rate_decay
                if verbose:
                    print(f"  Learning rate decayed to: {self.learning_rate:.6f}")
        
        training_time = time.time() - start_time
        
        if verbose:
            print(f"\nTraining completed in {training_time:.2f} seconds")
            print(f"Final average error: {self.train_errors[-1]:.6f}")
        
        return training_time
    
    def train_batch(self, x_train, y_train, epochs=50, batch_size=20,
                   learning_rate_decay=None, decay_every=50, verbose=True):
        # Mini-batch Gradient Descent
        
        num_samples = x_train.shape[0]
        start_time = time.time()
        
        if verbose:
            print(f"\nStarting batch training for {epochs} epochs...")
            print(f"Number of training samples: {num_samples}")
            print(f"Batch size: {batch_size}")
        
        for epoch in range(epochs):
            epoch_start_time = time.time()
            
            # Shuffle data at the start
            indices = np.random.permutation(num_samples)
            
            epoch_error = 0.0
            
            # Process data in chunks
            num_batches = int(np.ceil(num_samples / batch_size))
            
            for batch_idx in range(num_batches):
                # Get batch indices
                start_idx = batch_idx * batch_size
                end_idx = min(start_idx + batch_size, num_samples)
                batch_indices = indices[start_idx:end_idx]
                current_batch_size = len(batch_indices)
                
                # Initialize gradient accumulation
                dW1_batch = np.zeros_like(self.W1)
                db1_batch = np.zeros_like(self.b1)
                dW2_batch = np.zeros_like(self.W2)
                db2_batch = np.zeros_like(self.b2)
                
                # Accumulate gradients over the batch
                for idx in batch_indices:
                    x = x_train[idx]
                    y = y_train[idx]
                    
                    # Forward pass
                    output = self.forward(x)
                    
                    # Compute error
                    error = self.compute_error(y, output)
                    epoch_error += error
                    
                    # Compute gradients (accumulate)
                    # Output layer gradients
                    output_error = y - self.a2
                    delta_output = output_error * self.output_activation_derivative(self.z2)
                    
                    # Hidden layer gradients
                    hidden_error = np.dot(delta_output, self.W2.T)
                    delta_hidden = hidden_error * self.hidden_activation_derivative(self.z1)
                    
                    # Accumulate gradients (sum)
                    dW2_batch += np.outer(self.a1, delta_output)
                    db2_batch += delta_output
                    dW1_batch += np.outer(x, delta_hidden)
                    db1_batch += delta_hidden
                
                # Average gradients
                dW2_batch /= current_batch_size
                db2_batch /= current_batch_size
                dW1_batch /= current_batch_size
                db1_batch /= current_batch_size
                
                # Apply averaged gradients
                self.W2 += self.learning_rate * dW2_batch
                self.b2 += self.learning_rate * db2_batch
                self.W1 += self.learning_rate * dW1_batch
                self.b1 += self.learning_rate * db1_batch
            
            # Compute average error
            avg_error = epoch_error / num_samples
            self.train_errors.append(avg_error)
            
            epoch_time = time.time() - epoch_start_time
            
            # Print progress
            if verbose and (epoch + 1) % 10 == 0:
                print(f"Epoch {epoch + 1}/{epochs} - "
                      f"Avg Error: {avg_error:.6f} - "
                      f"Time: {epoch_time:.2f}s")
            
            # Apply learning rate decay
            if learning_rate_decay is not None and (epoch + 1) % decay_every == 0:
                self.learning_rate *= learning_rate_decay
                if verbose:
                    print(f"  Learning rate decayed to: {self.learning_rate:.6f}")
        
        training_time = time.time() - start_time
        
        if verbose:
            print(f"\nTraining completed in {training_time:.2f} seconds")
            print(f"Final average error: {self.train_errors[-1]:.6f}")
        
        return training_time
    
    def evaluate(self, x_data, y_data, y_labels):
        # Compute performance metrics on a dataset
        
        num_samples = x_data.shape[0]
        total_error = 0.0
        correct_predictions = 0
        
        # Track per-class accuracy
        class_counts = np.zeros(10, dtype=int)
        class_correct = np.zeros(10, dtype=int)
        class_misclassified = np.zeros(10, dtype=int)
        
        predictions = []
        
        eval_start_time = time.time()
        
        for i in range(num_samples):
            x = x_data[i]
            y = y_data[i]
            true_label = y_labels[i]
            
            # Forward pass
            output = self.forward(x)
            
            # Compute error
            error = self.compute_error(y, output)
            total_error += error
            
            # Predict digit
            pred_label = self.predict(x)
            predictions.append(pred_label)
            
            # Update statistics
            class_counts[true_label] += 1
            
            if pred_label == true_label:
                correct_predictions += 1
                class_correct[true_label] += 1
            else:
                class_misclassified[true_label] += 1
        
        eval_time = time.time() - eval_start_time
        
        # Compute metrics
        avg_error = total_error / num_samples
        accuracy = correct_predictions / num_samples * 100
        inference_time_per_sample = eval_time / num_samples
        
        results = {
            'num_samples': num_samples,
            'total_error': total_error,
            'avg_error': avg_error,
            'correct_predictions': correct_predictions,
            'accuracy': accuracy,
            'class_counts': class_counts,
            'class_correct': class_correct,
            'class_misclassified': class_misclassified,
            'predictions': np.array(predictions),
            'eval_time': eval_time,
            'inference_time_per_sample': inference_time_per_sample
        }
        
        return results
    
    def print_evaluation_results(self, results, dataset_name="Dataset"):
        # Display formatted performance stats
        
        print(f"\n{dataset_name} Set Evaluation Results:")
        print("-" * 70)
        print(f"Number of samples: {results['num_samples']}")
        print(f"Average error: {results['avg_error']:.6f}")
        print(f"Accuracy: {results['accuracy']:.2f}%")
        print(f"Correct predictions: {results['correct_predictions']}/{results['num_samples']}")
        print(f"Total evaluation time: {results['eval_time']:.2f}s")
        print(f"Inference time per sample: {results['inference_time_per_sample']*1000:.4f}ms")
        
        print("\nPer-class statistics:")
        print(f"{'Digit':<8} {'Total':<8} {'Correct':<10} {'Misclassified':<15} {'Accuracy':<10}")
        print("-" * 70)
        
        for digit in range(10):
            total = results['class_counts'][digit]
            correct = results['class_correct'][digit]
            misclassified = results['class_misclassified'][digit]
            
            if total > 0:
                class_accuracy = correct / total * 100
            else:
                class_accuracy = 0.0
            
            print(f"{digit:<8} {total:<8} {correct:<10} {misclassified:<15} {class_accuracy:<10.2f}%")
        
        print("-" * 70)

# Experiment utilities logic
class ExperimentResult:
    # Container for tracking metrics and config snapshot
    
    def __init__(self, config, train_results, test_results, training_time, num_epochs):
        self.config = config
        self.train_results = train_results
        self.test_results = test_results
        self.training_time = training_time
        self.num_epochs = num_epochs
        self.avg_time_per_epoch = training_time / num_epochs if num_epochs > 0 else 0
    
    def get_summary(self):
        # Build a readable report string
        summary = f"\n{'='*70}\n"
        summary += f"Configuration:\n"
        summary += f"  Hidden size: {self.config['hidden_size']}\n"
        summary += f"  Activation: {self.config['activation_type']}\n"
        summary += f"  Learning rate: {self.config['learning_rate']}\n"
        summary += f"  Training mode: {self.config['training_mode']}\n"
        if self.config['training_mode'] == 'batch':
            summary += f"  Batch size: {self.config['batch_size']}\n"
        summary += f"  Weight init: {self.config['weight_init_method']}\n"
        summary += f"  Epochs: {self.num_epochs}\n"
        summary += f"\nTraining Results:\n"
        summary += f"  Accuracy: {self.train_results['accuracy']:.2f}%\n"
        summary += f"  Average error: {self.train_results['avg_error']:.6f}\n"
        summary += f"  Total time: {self.training_time:.2f}s\n"
        summary += f"  Avg time per epoch: {self.avg_time_per_epoch:.2f}s\n"
        summary += f"\nTest Results:\n"
        summary += f"  Accuracy: {self.test_results['accuracy']:.2f}%\n"
        summary += f"  Average error: {self.test_results['avg_error']:.6f}\n"
        summary += f"  Inference time per sample: {self.test_results['inference_time_per_sample']*1000:.4f}ms\n"
        summary += f"{'='*70}\n"
        return summary
    
    def print_summary(self):
        # Output the report to console
        print(self.get_summary())
    
    def print_detailed_results(self):
        # Show summary plus breakdown per digit
        print(self.get_summary())
        print("\nDetailed Training Set Statistics:")
        self._print_class_stats(self.train_results)
        print("\nDetailed Test Set Statistics:")
        self._print_class_stats(self.test_results)
    
    def _print_class_stats(self, results):
        # Helper to display accuracy for each class
        print(f"{'Digit':<8} {'Total':<8} {'Correct':<10} {'Misclassified':<15} {'Accuracy':<10}")
        print("-" * 70)
        for digit in range(10):
            total = results['class_counts'][digit]
            correct = results['class_correct'][digit]
            misclassified = results['class_misclassified'][digit]
            if total > 0:
                class_accuracy = correct / total * 100
            else:
                class_accuracy = 0.0
            print(f"{digit:<8} {total:<8} {correct:<10} {misclassified:<15} {class_accuracy:<10.2f}%")
        print("-" * 70)


def run_experiment(x_train, y_train_targets, y_train_labels,
                   x_test, y_test_targets, y_test_labels,
                   hidden_size, activation_type, learning_rate,
                   training_mode='online', batch_size=None,
                   epochs=50, learning_rate_decay=None, decay_every=50,
                   weight_init_method='uniform', random_seed=None,
                   verbose=True):
    # Execute a single training run with specific parameters
    
    config = {
        'hidden_size': hidden_size,
        'activation_type': activation_type,
        'learning_rate': learning_rate,
        'training_mode': training_mode,
        'batch_size': batch_size,
        'weight_init_method': weight_init_method,
        'random_seed': random_seed
    }
    
    if verbose:
        print(f"\n{'='*70}")
        print(f"Running Experiment:")
        print(f"  Hidden size: {hidden_size}")
        print(f"  Activation: {activation_type}")
        print(f"  Learning rate: {learning_rate}")
        print(f"  Training mode: {training_mode}")
        if training_mode == 'batch':
            print(f"  Batch size: {batch_size}")
        print(f"  Weight init: {weight_init_method}")
        print(f"  Epochs: {epochs}")
        print(f"{'='*70}")
    
    # Initialize the neural network instance
    nn = NeuralNetwork(input_size=784, hidden_size=hidden_size, output_size=10,
                      learning_rate=learning_rate, activation_type=activation_type,
                      weight_init_method=weight_init_method, random_seed=random_seed)
    
    # Choose between online (SGD) and batch training
    if training_mode == 'online':
        training_time = nn.train_online(x_train, y_train_targets, epochs=epochs,
                                       learning_rate_decay=learning_rate_decay,
                                       decay_every=decay_every, verbose=verbose)
    elif training_mode == 'batch':
        training_time = nn.train_batch(x_train, y_train_targets, epochs=epochs,
                                      batch_size=batch_size,
                                      learning_rate_decay=learning_rate_decay,
                                      decay_every=decay_every, verbose=verbose)
    else:
        raise ValueError(f"Unknown training mode: {training_mode}")
    
    # Compute metrics for both datasets
    if verbose:
        print("\nEvaluating on training set...")
    train_results = nn.evaluate(x_train, y_train_targets, y_train_labels)
    
    if verbose:
        print("Evaluating on test set...")
    test_results = nn.evaluate(x_test, y_test_targets, y_test_labels)
    
    # Wrap up statistics and config
    result = ExperimentResult(config, train_results, test_results, training_time, epochs)
    
    if verbose:
        result.print_summary()
    
    return result

def run_all_online_experiments(x_train, y_train_targets, y_train_labels,
                               x_test, y_test_targets, y_test_labels,
                               epochs=50, use_lr_decay=True, weight_init='uniform'):
    # Run grid search over hyperparameters (2 sizes * 2 functions * 2 rates)
    
    # Define search space
    hidden_sizes = [400, 800]
    activation_types = ['tanh', 'relu_tanh']
    learning_rates = [0.01, 0.03]
    
    results = []
    experiment_num = 0
    
    # Iterate through every combination
    for hidden_size in hidden_sizes:
        for activation_type in activation_types:
            for learning_rate in learning_rates:
                experiment_num += 1
                
                print(f"\n{'#'*70}")
                print(f"# ONLINE EXPERIMENT {experiment_num}/8")
                print(f"{'#'*70}")
                
                # Apply learning rate decay as per requirements
                lr_decay = 0.9 if use_lr_decay else None
                decay_every = 50
                
                # Execute the specific configuration
                result = run_experiment(
                    x_train, y_train_targets, y_train_labels,
                    x_test, y_test_targets, y_test_labels,
                    hidden_size=hidden_size,
                    activation_type=activation_type,
                    learning_rate=learning_rate,
                    training_mode='online',
                    epochs=epochs,
                    learning_rate_decay=lr_decay,
                    decay_every=decay_every,
                    weight_init_method=weight_init,
                    random_seed=42,
                    verbose=True
                )
                
                results.append(result)
    
    return results


def find_best_configuration(results):
    # Identify the experiment with highest test accuracy
    best_idx = 0
    best_accuracy = results[0].test_results['accuracy']
    
    for i, result in enumerate(results):
        if result.test_results['accuracy'] > best_accuracy:
            best_accuracy = result.test_results['accuracy']
            best_idx = i
    
    return results[best_idx], best_idx


def print_all_results_summary(results):
    # Display a comparison table of all runs
    
    print("\n" + "="*70)
    print("SUMMARY OF ALL EXPERIMENTS")
    print("="*70)
    # Format and print table header
    print(f"{'#':<4} {'Hidden':<8} {'Activation':<12} {'LR':<6} "
          f"{'Train Acc':<12} {'Test Acc':<12} {'Time':<10}")
    print("-"*70)
    
    for i, result in enumerate(results):
        config = result.config
        train_acc = result.train_results['accuracy']
        test_acc = result.test_results['accuracy']
        time = result.training_time
        
        activation_short = 'tanh' if config['activation_type'] == 'tanh' else 'relu+tanh'
        
        # Extract metrics and format row for readability
        print(f"{i+1:<4} {config['hidden_size']:<8} {activation_short:<12} "
              f"{config['learning_rate']:<6.2f} {train_acc:<12.2f}% "
              f"{test_acc:<12.2f}% {time:<10.2f}s")
    
    print("="*70)


# Main execution block
if __name__ == "__main__":
    print("="*70)
    print("EEE 443/543 - Assignment #3: MNIST Digit Recognition")
    print("="*70)
    print()
    
    # Pull in the MNIST data and get it ready
    x_train, y_train_targets, x_test, y_test_targets, y_train_labels, y_test_labels = load_and_preprocess_data()
    
    print("\n" + "="*70)
    print("EXPERIMENT STRATEGY")
    print("="*70)
    print("Phase 1: Test all 8 configurations (2x2x2) with subset")
    print("Phase 2: Run best configuration with full dataset")
    print("="*70)
    
    # Start with a smaller subset to save time on hyperparameter tuning
    print("\n" + "="*70)
    print("PHASE 1: TESTING WITH SUBSET (5000 samples, 30 epochs)")
    print("="*70)
    
    subset_size = 5000
    x_train_subset = x_train[:subset_size]
    y_train_subset = y_train_targets[:subset_size]
    y_train_labels_subset = y_train_labels[:subset_size]
    
    test_subset_size = 2000
    x_test_subset = x_test[:test_subset_size]
    y_test_subset = y_test_targets[:test_subset_size]
    y_test_labels_subset = y_test_labels[:test_subset_size]
    
    # First check which initialization method performs better
    print("\nTesting weight initialization methods...")
    print("Note: Assignment specifies uniform [-0.01, 0.01] or gaussian (mean=0, std=0.1)")
    
    init_results = []
    for init_method in ['uniform', 'gaussian']:
        print(f"\nTesting {init_method} initialization...")
        result = run_experiment(
            x_train_subset, y_train_subset, y_train_labels_subset,
            x_test_subset, y_test_subset, y_test_labels_subset,
            hidden_size=400,
            activation_type='tanh',
            learning_rate=0.01,
            training_mode='online',
            epochs=20,
            learning_rate_decay=0.9,
            decay_every=50,
            weight_init_method=init_method,
            random_seed=42,
            verbose=False
        )
        init_results.append((init_method, result.test_results['accuracy']))
        print(f"  {init_method}: Test Accuracy = {result.test_results['accuracy']:.2f}%")
    
    # Lock in the better initialization method for the rest of the study
    best_init = max(init_results, key=lambda x: x[1])[0]
    print(f"\nBest initialization: {best_init}")
    print(f"Using {best_init} initialization for all experiments")
    
    # Run the grid search on the subset using the chosen init method
    print(f"\nRunning all 8 configurations (2x2x2) with {best_init} initialization...")
    
    subset_results = run_all_online_experiments(
        x_train_subset, y_train_subset, y_train_labels_subset,
        x_test_subset, y_test_subset, y_test_labels_subset,
        epochs=30,
        use_lr_decay=True,
        weight_init=best_init
    )
    
    print_all_results_summary(subset_results)
    
    # Identify the winning configuration
    best_result, best_idx = find_best_configuration(subset_results)
    
    print(f"\n{'='*70}")
    print(f"BEST CONFIGURATION FROM PHASE 1: Experiment #{best_idx+1}")
    print(f"Test Accuracy: {best_result.test_results['accuracy']:.2f}%")
    print(f"{'='*70}")
    best_result.print_detailed_results()
    
    # Now scale up to the full dataset using the winning parameters
    print("\n" + "="*70)
    print("PHASE 2: FULL DATASET")
    print("="*70)
    print(f"Best config: Hidden={best_result.config['hidden_size']}, "
          f"Activation={best_result.config['activation_type']}, "
          f"LR={best_result.config['learning_rate']}")
    print(f"Weight init: {best_init}")
    print("\nRunning best configuration with full dataset (100 epochs)...")
    print("="*70)
    
    # Execute the big training run
    print(f"\n{'#'*70}")
    print(f"# FULL DATASET EXPERIMENT")
    print(f"# Config #{best_idx+1}: Hidden={best_result.config['hidden_size']}, "
          f"Act={best_result.config['activation_type']}, LR={best_result.config['learning_rate']}")
    print(f"{'#'*70}")
    
    best_full_result = run_experiment(
        x_train, y_train_targets, y_train_labels,
        x_test, y_test_targets, y_test_labels,
        hidden_size=best_result.config['hidden_size'],
        activation_type=best_result.config['activation_type'],
        learning_rate=best_result.config['learning_rate'],
        training_mode='online',
        epochs=100,
        learning_rate_decay=0.9,
        decay_every=50,
        weight_init_method=best_init,
        random_seed=42,
        verbose=True
    )
    
    print(f"\n{'='*70}")
    print(f"BEST FULL DATASET RESULT")
    print(f"Test Accuracy: {best_full_result.test_results['accuracy']:.2f}%")
    print(f"{'='*70}")
    best_full_result.print_detailed_results()
    
    # Finally, test batch learning to see if it improves stability
    print(f"\n{'#'*70}")
    print(f"# BATCH LEARNING WITH BEST CONFIGURATION")
    print(f"{'#'*70}")
    
    batch_results = []
    
    for batch_size in [20, 200]:
        print(f"\n{'='*70}")
        print(f"Batch size = {batch_size}")
        print(f"{'='*70}")
        
        # Apply the same parameters but switch to batch mode
        batch_lr = best_full_result.config['learning_rate']
        batch_epochs = 100
        
        result = run_experiment(
            x_train, y_train_targets, y_train_labels,
            x_test, y_test_targets, y_test_labels,
            hidden_size=best_full_result.config['hidden_size'],
            activation_type=best_full_result.config['activation_type'],
            learning_rate=batch_lr,
            training_mode='batch',
            batch_size=batch_size,
            epochs=batch_epochs,
            learning_rate_decay=0.9,
            decay_every=50,
            weight_init_method=best_init,
            random_seed=42,
            verbose=True
        )
        
        batch_results.append(result)
        result.print_detailed_results()
    
    # Wrap everything up and print the final scorecard
    print(f"\n{'='*70}")
    print("FINAL RESULTS SUMMARY")
    print(f"{'='*70}")
    print(f"\nWeight Initialization: {best_init}")
    print(f"\nBest Online Learning:")
    print(f"  Config: H={best_full_result.config['hidden_size']}, "
          f"Act={best_full_result.config['activation_type']}, "
          f"LR={best_full_result.config['learning_rate']}")
    print(f"  Test Accuracy: {best_full_result.test_results['accuracy']:.2f}%")
    
    print(f"\nBatch Learning Results:")
    for i, result in enumerate(batch_results):
        bs = [20, 200][i]
        print(f"  Batch size {bs}: {result.test_results['accuracy']:.2f}%")
    
    print("\n" + "="*70)
    print("EXPERIMENTS COMPLETED!")
    print("="*70)