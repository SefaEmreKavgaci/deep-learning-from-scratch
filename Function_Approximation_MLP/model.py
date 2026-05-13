import numpy as np
import matplotlib.pyplot as plt

np.random.seed(456)

class TwoLayerNN:
    # Input then hidden (tanh) then Output
    
    def __init__(self, n_hidden, eta):
        # Store the hyperparameters
        self.n_hidden = n_hidden
        self.eta = eta
        self.eta_init = eta
        
        # Initialize weights
        self.W1 = np.random.randn(2, n_hidden) * np.sqrt(1.0)

        self.W2 = np.random.randn(n_hidden + 1, 1) * np.sqrt(2.0 / (n_hidden + 1))
        
    def forward(self, X):
        # Hidden layer calculation
        self.z1 = X @ self.W1
        self.a1 = np.tanh(self.z1) # Apply tanh activation
        
        self.a1_bias = np.c_[self.a1, -np.ones(len(X))]
        
        # Output layer calculation
        self.y = self.a1_bias @ self.W2

        return self.y.flatten()
    
    def backward(self, X, d, y):
        N = len(X)
        
        # Calculate the output gradient (delta_k)
        dy = (d - y).reshape(-1, 1) / N
        
        # Calculate gradient for W2
        dW2 = self.a1_bias.T @ dy
        
        # Backpropagate the error to the hidden layer
        dz1 = (dy @ self.W2[:-1].T) * (1 - self.a1**2)
        
        # Calculate gradient for W1
        dW1 = X.T @ dz1
        
        # Gradient clipping.
        dW2 = np.clip(dW2, -5, 5)
        dW1 = np.clip(dW1, -5, 5)
        
        self.W2 += self.eta * dW2
        self.W1 += self.eta * dW1
    
    def train(self, X, d, max_epochs=25000, target_err=1e-4):
        history = [] # To store the error at each epoch
        best_err = np.inf

        patience_stop = 0
        patience_decay = 0
        
        for epoch in range(max_epochs):
            # Forward pass
            y = self.forward(X)
            
            # Calculate error
            err = np.mean((d - y)**2)
            history.append(err)
            
            if err < best_err:
                best_err = err
                best_W1 = self.W1.copy()
                best_W2 = self.W2.copy()
                patience_stop = 0
            else:
                patience_stop += 1
                patience_decay += 1
            
            # Check if we reached the goal
            if err <= target_err:
                break
            
            # Learning rate decay.
            if patience_decay > 20:
                self.eta *= 0.95
                patience_decay = 0
            
            # Backward pass
            self.backward(X, d, y)
            
            # Check for early stopping
            if patience_stop > 200:
                self.W1 = best_W1
                self.W2 = best_W2
                break
        
        return epoch + 1, best_err, history


def h(x):
    return 0.25 * x**2 * np.sin(x)


def get_data(N):
    # Generates training and test datasets.

    i = np.arange(1, 8*N + 2)
    x_tr = -np.pi + np.pi * (i - 1) / (4 * N)
    d_tr = h(x_tr) # Desired output is h(x)

    X_tr = np.c_[x_tr, -np.ones(len(x_tr))]

    x_te = (x_tr[:-1] + x_tr[1:]) / 2
    d_te = h(x_te)
    X_te = np.c_[x_te, -np.ones(len(x_te))]
    
    return X_tr, d_tr, X_te, d_te, x_tr, x_te


def run_exp(n, eta, N):
    # Creates a new network, trains it, and tests it.

    X_tr, d_tr, X_te, d_te, x_tr, x_te = get_data(N)
    
    # Create the network
    nn = TwoLayerNN(n, eta)
    
    # Train it
    epochs, train_err, hist = nn.train(X_tr, d_tr)
    
    # Test it on the test set
    y_te = nn.forward(X_te)
    test_err = np.mean((d_te - y_te)**2)
    
    # Store all the results in a dictionary
    return {
        'n': n, 'eta': eta, 'N': N,
        'epochs': epochs,
        'train_err': train_err,
        'test_err': test_err,
        'history': hist,
        'nn': nn,
        'x_tr': x_tr,
        'd_tr': d_tr
    }


def plot_result(res):
    # Plots the training curve and the final function approximation for a single experiment.
    
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10, 4))
    
    # Plot 1: Training error vs. epoch
    ax1.semilogy(res['history'])
    ax1.axhline(1e-4, color='r', ls='--', alpha=0.5, label='Target (1e-4)')
    ax1.set_xlabel('Epoch')
    ax1.set_ylabel('E_ave')
    ax1.set_title(f"Training: n={res['n']}, η={res['eta']}, N={res['N']}")
    ax1.legend()
    ax1.grid(True, alpha=0.3)
    
    # Plot 2: The actual function vs. the network's approximation
    x = np.linspace(-np.pi, np.pi, 200)
    y_true = h(x)
    X = np.c_[x, -np.ones(len(x))]
    y_nn = res['nn'].forward(X)
    
    ax2.plot(x, y_true, 'b-', label='h(x)', lw=2)
    ax2.plot(x, y_nn, 'r--', label='y(x)', lw=1.5)
    ax2.scatter(res['x_tr'], res['d_tr'], c='g', s=10, alpha=0.3, label='Training points')
    ax2.set_xlabel('x')
    ax2.set_ylabel('y')
    ax2.set_title(f"Approximation: n={res['n']}, η={res['eta']}, N={res['N']}")
    ax2.legend()
    ax2.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.show()


def create_all_plots(results):
    #Generates all the summary plots needed for the report by comparing all the experiments.

    # PLOT 1 & 2: Hyperparameter Analysis
    print("\nCreating Hyperparameter Analysis plots (1/2)...")
    fig1, axes1 = plt.subplots(1, 2, figsize=(12, 5))
    
    # Plot 1a: Effect of n on test error
    ax = axes1[0]
    for eta in [0.1, 0.3, 0.5]:
        for N in [30]: 
            ns = []
            errs = []
            for r in results:
                if r['eta'] == eta and r['N'] == N:
                    ns.append(r['n'])
                    errs.append(r['test_err'])
            ax.plot(ns, errs, 'o-', label=f'η={eta}', linewidth=1.5)
    ax.set_xlabel('Number of Hidden Neurons (n)')
    ax.set_ylabel('Test Error')
    ax.set_title('Effect of Hidden Layer Size (N=30)')
    ax.set_yscale('log')
    ax.legend()
    ax.grid(True, alpha=0.3)
    
    # Plot 1b: Effect of learning rate on convergence speed
    ax = axes1[1]

    configs = {
        10: {'marker': 's', 'color': '#1f77b4', 'linestyle': '-'},
        15: {'marker': 'D', 'color': '#ff7f0e', 'linestyle': '--'},
        20: {'marker': '^', 'color': '#2ca02c', 'linestyle': '-.'}
    }

    for n in [10, 15, 20]:
        for N in [30]:
            etas = []
            epochs = []
            for r in results:
                if r['n'] == n and r['N'] == N:
                    etas.append(r['eta'])
                    epochs.append(r['epochs'])
            if etas:
                ax.plot(etas, epochs, 
                    marker=configs[n]['marker'],
                    color=configs[n]['color'],
                    linestyle=configs[n]['linestyle'],
                    linewidth=3,
                    markersize=12,
                    markeredgewidth=2,
                    markeredgecolor='white',
                    label=f'n={n}')

    ax.set_xlabel('Learning Rate (η)', fontsize=11)
    ax.set_ylabel('Epochs to Convergence', fontsize=11)
    ax.set_title('Convergence Speed (N=30)', fontsize=12)
    ax.legend(fontsize=10)
    ax.grid(True, alpha=0.3)
    ax.set_ylim(bottom=0)
    
    plt.suptitle('Hyperparameter Analysis (Part 1)', fontsize=14)
    plt.tight_layout()
    plt.show()
    
    print("Creating Hyperparameter Analysis plots (2/2)...")
    fig2, axes2 = plt.subplots(1, 2, figsize=(12, 5))
    
    # Plot 2a: Effect of N on test error
    ax = axes2[0]
    for n in [10, 15, 20]:
        for eta in [0.3]:
            Ns = []
            errs = []
            for r in results:
                if r['n'] == n and r['eta'] == eta:
                    Ns.append(r['N'])
                    errs.append(r['test_err'])
            ax.plot(Ns, errs, '^-', label=f'n={n}', linewidth=1.5)
    ax.set_xlabel('Dataset Size Parameter (N)')
    ax.set_ylabel('Test Error')
    ax.set_title('Effect of Dataset Size (η=0.3)')
    ax.set_yscale('log')
    ax.legend()
    ax.grid(True, alpha=0.3)
    
    # Plot 2b: Train Error vs Test Error
    ax = axes2[1]
    train_errs = [r['train_err'] for r in results]
    test_errs = [r['test_err'] for r in results]

    # Color code by n value
    colors = ['blue' if r['n']==10 else 'green' if r['n']==15 else 'red' for r in results]
    ax.scatter(train_errs, test_errs, c=colors, alpha=0.6, s=50)
    ax.plot([1e-5, 1], [1e-5, 1], 'k--', alpha=0.3, linewidth=1) # The y=x line
    ax.set_xlabel('Training Error')
    ax.set_ylabel('Test Error')
    ax.set_title('Generalization Performance')
    ax.set_xscale('log')
    ax.set_yscale('log')
    ax.grid(True, alpha=0.3)
    
    # Need a custom legend for the scatter plot
    from matplotlib.patches import Patch
    legend_elements = [Patch(facecolor='blue', label='n=10'),
                       Patch(facecolor='green', label='n=15'),
                       Patch(facecolor='red', label='n=20')]
    ax.legend(handles=legend_elements)
    
    plt.suptitle('Hyperparameter Analysis (Part 2)', fontsize=14)
    plt.tight_layout()
    plt.show()
    
    # PLOT 3: Learning Curves
    print("Creating Learning Curve plots...")
    fig, axes = plt.subplots(1, 3, figsize=(15, 4))
    for idx, n in enumerate([10, 15, 20]):
        ax = axes[idx]
        for eta in [0.1, 0.3, 0.5]:
            for r in results:
                # Plot curves for N=30
                if r['n'] == n and r['eta'] == eta and r['N'] == 30:
                    ax.semilogy(r['history'], label=f'η={eta}', linewidth=1.5)
        ax.axhline(1e-4, color='black', ls='--', alpha=0.5, linewidth=1) # Target error line
        ax.set_xlabel('Epoch')
        ax.set_ylabel('E_ave')
        ax.set_title(f'Learning Curves for n={n}, N=30')
        ax.legend()
        ax.grid(True, alpha=0.3)
        ax.set_xlim([0, 25000])
    
    plt.suptitle('Training Progress Comparison', fontsize=14)
    plt.tight_layout()
    plt.show()
    
    # PLOT 4: Best Approximations
    print("Creating Best Approximation plots...")
    fig, axes = plt.subplots(1, 3, figsize=(15, 4))
    for idx, n in enumerate([10, 15, 20]):
        # Find the best run for this value
        results_n = [r for r in results if r['n'] == n]
        best = min(results_n, key=lambda x: x['test_err'])
        
        ax = axes[idx]
        x = np.linspace(-np.pi, np.pi, 500)
        y_true = h(x)
        X = np.c_[x, -np.ones(len(x))] # Add bias
        y_nn = best['nn'].forward(X)
        
        ax.plot(x, y_true, 'b-', label='h(x)', linewidth=2)
        ax.plot(x, y_nn, 'r--', label='NN output', linewidth=1.5)
        ax.scatter(best['x_tr'], best['d_tr'], c='green', s=15, alpha=0.3)
        ax.set_xlabel('x')
        ax.set_ylabel('y')

        # Title shows the params for this best run
        ax.set_title(f'Best for n={n}\n(η={best["eta"]}, N={best["N"]}, err={best["test_err"]:.2e})')
        ax.legend()
        ax.grid(True, alpha=0.3)
        ax.set_xlim([-np.pi, np.pi])
        
    plt.suptitle('Best Approximations for Each Hidden Layer Size', fontsize=14)
    plt.tight_layout()
    plt.show()


def main():
    # Define the hyperparameters to test
    N_vals = [20, 30, 40] # Dataset sizes
    n_vals = [10, 15, 20] # Hidden neurons
    eta_vals = [0.1, 0.3, 0.5] # Learning rates
    
    results = []
    
    print(f"\nRunning {len(N_vals)*len(n_vals)*len(eta_vals)} experiments...")
    print("-"*60)
    
    # This is the main experiment loop
    for N in N_vals:
        print(f"\nDataset size N = {N}:")
        for n in n_vals:
            for eta in eta_vals:
                print(f"  n={n:2}, η={eta:.1f}, N={N:2}", end=" ... ")
                
                # Run the experiment
                res = run_exp(n, eta, N)
                results.append(res)
                
                # Print a quick summary
                print(f"epochs={res['epochs']:4d}, train={res['train_err']:.2e}, test={res['test_err']:.2e}")
    
    # Generate all the plots for the report
    create_all_plots(results)
    
    # FINAL SUMMARY TABLE
    print("\n" + "="*60)
    print(" RESULTS SUMMARY")
    print("="*60)
    
    print(f"\n{'n':>4} {'η':>6} {'N':>4} {'Epochs':>8} {'Train Error':>13} {'Test Error':>13}")
    print("-"*60)
    
    # Sort results for readability
    results.sort(key=lambda r: (r['n'], r['eta'], r['N']))
    
    for r in results:
        print(f"{r['n']:4d} {r['eta']:6.1f} {r['N']:4d} {r['epochs']:8d} "
              f"{r['train_err']:13.6e} {r['test_err']:13.6e}")
    
    # Find and print the single best configuration
    best = min(results, key=lambda x: x['test_err'])
    print("\n" + "="*60)
    print(" BEST CONFIGURATION")
    print("="*60)
    print(f"Hidden neurons (n): {best['n']}")
    print(f"Learning rate (η): {best['eta']}")
    print(f"Dataset size (N): {best['N']}")
    print(f"Test Error: {best['test_err']:.6e}")
    print(f"Training Error: {best['train_err']:.6e}")
    print(f"Epochs: {best['epochs']}")
    
    print("="*60)
    
    return results


if __name__ == "__main__":
    results = main()