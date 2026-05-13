import numpy as np
import matplotlib.pyplot as plt

np.random.seed(26)

# generating 100 and 500 random data points
data100 = np.random.uniform(0, 1, (100, 2))
data500 = np.random.uniform(0, 1, (500, 2))

a = np.random.uniform(0, 1)
b = np.random.uniform(0, 1)

# Class distribution with 100 points
x1_100 = data100[:, 0]
x2_100 = data100[:, 1]

# this is the actual decision boundary
line100 = a + (b - a) * x1_100

labels100 = (x2_100 >= line100).astype(int)

print(f"Separating line: from (0, {a}) to (1, {b})")
print(f"Class 1 count: {np.sum(labels100)}")
print(f"Class 2 count: {100 - np.sum(labels100)}")

class1_100 = data100[labels100 == 1]
class2_100 = data100[labels100 == 0]
plt.figure(figsize=(8, 8))

plt.scatter(class1_100[:, 0], class1_100[:, 1], c='red', label='Class 1', s=50)
plt.scatter(class2_100[:, 0], class2_100[:, 1], c='blue', label='Class 2', s=50)

x_line_100 = np.array([0, 1])
y_line_100 = np.array([a, b])
plt.plot(x_line_100, y_line_100, label='Separator')

plt.xlabel('x1')
plt.ylabel('x2')
plt.title("Class distribution with 100 points")
plt.legend()
plt.grid(True)
plt.show()

# Class distribution with 500 points
x1_500 = data500[:, 0]
x2_500 = data500[:, 1]

line500 = a + (b - a) * x1_500

labels500 = (x2_500 >= line500).astype(int)

print(f"Separating line: from (0, {a}) to (1, {b})")
print(f"Class 1 count: {np.sum(labels500)}")
print(f"Class 2 count: {500 - np.sum(labels500)}")

class1_500 = data500[labels500 == 1]
class2_500 = data500[labels500 == 0]
plt.figure(figsize=(8, 8))

plt.scatter(class1_500[:, 0], class1_500[:, 1], c='red', label='Class 1', s=50)
plt.scatter(class2_500[:, 0], class2_500[:, 1], c='blue', label='Class 2', s=50)

x_line_500 = np.array([0, 1])
y_line_500 = np.array([a, b])
plt.plot(x_line_500, y_line_500, label='Separator')

plt.xlabel('x1')
plt.ylabel('x2')
plt.title("Class distribution with 500 points")
plt.legend()
plt.grid(True)
plt.show()

# this function outputs the prediction using step function
def output_function(x1, x2, w1, w2, theta):
    v = w1 * x1 + w2 * x2 + theta

    if v >= 0:
        return 1
    else:
        return 0

# training function that implements the perceptron learning algorithm
def train_function(points, labels, learning_rate, max_epochs=1000):
    n = len(points)

    # we initialize random weights at first
    w1 = np.random.uniform(-1, 1)
    w2 = np.random.uniform(-1, 1)
    theta = np.random.uniform(-1, 1)

    misclassifications_history = []

    for epoch in range(max_epochs):
        misclassified_count = 0

        for i in range(n):
            x1 = points[i, 0]
            x2 = points[i, 1]
            label = labels[i]

            result = output_function(x1, x2, w1, w2, theta)

            if result != label:
                misclassified_count += 1

                # we update weights and bias according to the error
                error = label - result
                w1 = w1 + learning_rate * error * x1
                w2 = w2 + learning_rate * error * x2
                theta = theta + learning_rate * error

        misclassifications_history.append(misclassified_count)

        print(f"Epoch {epoch + 1}: {misclassified_count} misclassifications")

        if misclassified_count == 0:
            print(f"Converged in {epoch + 1}th epoch")
            break

    return w1, w2, theta, misclassifications_history

# this function can be thought as the main function that calls training and plotting functions for different n's and learning rates
def func(n_data, lr, data, labels):
  print("\n*****START*****")
  print(f"Learning_rate ={lr}")
  print(f"Number of data ={n_data}")
  w1, w2, theta, history = train_function(data, labels, lr)
  print(f"\nFinal weights: w1={w1}, w2={w2}, theta={theta}")
  print(f"Total epochs: {len(history)}")

  class1 = data[labels == 1]
  class2 = data[labels == 0]
  plt.figure(figsize=(8, 8))

  plt.scatter(class1[:, 0], class1[:, 1], c='red', label='Class 1', s=50)
  plt.scatter(class2[:, 0], class2[:, 1], c='blue', label='Class 2', s=50)

  x_line = np.array([0, 1])
  y_line = np.array([a, b])
  plt.plot(x_line, y_line, label='Separator')

  x_line_learned = np.array([0, 1])
  y_line_learned = -(w1 / w2) * x_line - (theta / w2)
  plt.plot(x_line_learned, y_line_learned, 'k--', label='Learned Line')

  plt.xlabel('x1')
  plt.ylabel('x2')
  plt.legend()
  plt.grid(True)
  plt.show()

  plt.figure(figsize=(10, 6))
  epochs = range(1, len(history) + 1)
  plt.plot(epochs, history)
  plt.xlabel('epoch')
  plt.ylabel('misclassifications')
  plt.title("Num of misclassifications vs epoch")
  plt.show()

func(100, 1, data100, labels100)
func(500, 1, data500, labels500)

func(100, 10, data100, labels100)
func(500, 10, data500, labels500)

func(100, 0.1, data100, labels100)
func(500, 0.1, data500, labels500)

