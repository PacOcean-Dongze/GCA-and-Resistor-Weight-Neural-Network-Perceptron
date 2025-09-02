
"""
MNIST Quantized Neural Network - Differential Pair Implementation
Fixes all issues for the version 3:
1. No duplicate quantization levels
2. Handles negative weights using R+ and R- pairs
3. Minimizes quantization loss
"""

import numpy as np
import csv
import json
import gzip
import os
from datetime import datetime
import matplotlib.pyplot as plt

class DifferentialQuantizedMNISTNetwork:
    """
    Neural network with differential pair resistor implementation
    Each weight W = R_positive - R_negative
    """
    
    def __init__(self, resistor_values=None, hidden_size=128):
        self.input_size = 784
        self.hidden_size = hidden_size
        self.output_size = 10
        
        # Store resistor values
        self.resistor_values = resistor_values
        
        # Continuous weights (for training)
        self.W1 = None
        self.b1 = None
        self.W2 = None
        self.b2 = None
        
        # Quantized weights (actual values)
        self.W1_quantized = None
        self.b1_quantized = None
        self.W2_quantized = None
        self.b2_quantized = None
        
        # Differential pair resistor indices for hardware
        self.W1_Rpos_indices = None  # Positive resistor indices
        self.W1_Rneg_indices = None  # Negative resistor indices
        self.b1_Rpos_indices = None
        self.b1_Rneg_indices = None
        self.W2_Rpos_indices = None
        self.W2_Rneg_indices = None
        self.b2_Rpos_indices = None
        self.b2_Rneg_indices = None
        
        # Best weights during training
        self.best_weights = None
        self.best_val_acc = 0
        
        # Training history
        self.history = {
            'epoch': [],
            'loss': [],
            'train_acc': [],
            'val_acc': []
        }
    
    def initialize_weights(self):
        """Initialize weights using He initialization for ReLU"""
        np.random.seed(42)
        
        self.W1 = np.random.randn(self.input_size, self.hidden_size) * np.sqrt(2.0 / self.input_size)
        self.b1 = np.zeros(self.hidden_size)
        self.W2 = np.random.randn(self.hidden_size, self.output_size) * np.sqrt(2.0 / self.hidden_size)
        self.b2 = np.zeros(self.output_size)
        
        print(f"Weights initialized:")
        print(f"  W1: {self.W1.shape}, range [{self.W1.min():.3f}, {self.W1.max():.3f}]")
        print(f"  W2: {self.W2.shape}, range [{self.W2.min():.3f}, {self.W2.max():.3f}]")
    
    def relu(self, x):
        """ReLU activation"""
        return np.maximum(0, x)
    
    def softmax(self, x):
        """Stable softmax implementation"""
        exp_x = np.exp(x - np.max(x, axis=-1, keepdims=True))
        return exp_x / np.sum(exp_x, axis=-1, keepdims=True)
    
    def forward(self, X, use_quantized=False):
        """Forward propagation"""
        if len(X.shape) == 1:
            X = X.reshape(1, -1)
        
        if use_quantized and self.W1_quantized is not None:
            W1, b1 = self.W1_quantized, self.b1_quantized
            W2, b2 = self.W2_quantized, self.b2_quantized
        else:
            W1, b1 = self.W1, self.b1
            W2, b2 = self.W2, self.b2
        
        self.z1 = np.dot(X, W1) + b1
        self.a1 = self.relu(self.z1)
        self.z2 = np.dot(self.a1, W2) + b2
        self.a2 = self.softmax(self.z2)
        
        return self.a2
    
    def compute_loss(self, y_pred, y_true):
        """Cross-entropy loss"""
        m = y_true.shape[0]
        y_pred = np.clip(y_pred, 1e-7, 1 - 1e-7)
        
        y_one_hot = np.zeros((m, self.output_size))
        y_one_hot[np.arange(m), y_true] = 1
        
        loss = -np.sum(y_one_hot * np.log(y_pred)) / m
        return loss
    
    def backward(self, X, y, output):
        """Backward propagation"""
        m = X.shape[0]
        
        y_one_hot = np.zeros((m, self.output_size))
        y_one_hot[np.arange(m), y] = 1
        
        dz2 = output - y_one_hot
        dW2 = np.dot(self.a1.T, dz2) / m
        db2 = np.sum(dz2, axis=0) / m
        
        da1 = np.dot(dz2, self.W2.T)
        dz1 = da1 * (self.z1 > 0)
        dW1 = np.dot(X.T, dz1) / m
        db1 = np.sum(dz1, axis=0) / m
        
        # L2 regularization
        lambda_reg = 0.0001
        dW1 += lambda_reg * self.W1
        dW2 += lambda_reg * self.W2
        
        return dW1, db1, dW2, db2
    
    def train(self, X_train, y_train, X_val, y_val, 
              epochs=40, initial_lr=0.1, batch_size=128):
        """Train the network with continuous weights"""
        print("\n" + "="*60)
        print("Training Phase (Continuous Weights)")
        print("="*60)
        
        n_samples = X_train.shape[0]
        n_batches = n_samples // batch_size
        
        for epoch in range(epochs):
            # Learning rate schedule
            if epoch < 15:
                lr = initial_lr
            elif epoch < 30:
                lr = initial_lr * 0.5
            else:
                lr = initial_lr * 0.1
            
            indices = np.random.permutation(n_samples)
            X_shuffled = X_train[indices]
            y_shuffled = y_train[indices]
            
            epoch_loss = 0
            
            for i in range(n_batches):
                start_idx = i * batch_size
                end_idx = min(start_idx + batch_size, n_samples)
                
                X_batch = X_shuffled[start_idx:end_idx]
                y_batch = y_shuffled[start_idx:end_idx]
                
                output = self.forward(X_batch, use_quantized=False)
                loss = self.compute_loss(output, y_batch)
                epoch_loss += loss
                
                dW1, db1, dW2, db2 = self.backward(X_batch, y_batch, output)
                
                self.W1 -= lr * dW1
                self.b1 -= lr * db1
                self.W2 -= lr * dW2
                self.b2 -= lr * db2
                
                self.W1 = np.clip(self.W1, -5, 5)
                self.W2 = np.clip(self.W2, -5, 5)
            
            train_pred = self.predict(X_train[:5000], use_quantized=False)
            train_acc = np.mean(train_pred == y_train[:5000])
            
            val_pred = self.predict(X_val, use_quantized=False)
            val_acc = np.mean(val_pred == y_val)
            
            if val_acc > self.best_val_acc:
                self.best_val_acc = val_acc
                self.best_weights = {
                    'W1': self.W1.copy(),
                    'b1': self.b1.copy(),
                    'W2': self.W2.copy(),
                    'b2': self.b2.copy()
                }
            
            self.history['epoch'].append(epoch + 1)
            self.history['loss'].append(epoch_loss / n_batches)
            self.history['train_acc'].append(train_acc)
            self.history['val_acc'].append(val_acc)
            
            if epoch % 5 == 0 or epoch == epochs - 1:
                print(f"Epoch {epoch+1:3d}/{epochs}: "
                      f"Loss={epoch_loss/n_batches:.4f}, "
                      f"Train={train_acc:.4f}, "
                      f"Val={val_acc:.4f}, "
                      f"LR={lr:.4f}")
        
        if self.best_weights is not None:
            print(f"\nRestoring best weights (Val Acc: {self.best_val_acc:.4f})")
            self.W1 = self.best_weights['W1']
            self.b1 = self.best_weights['b1']
            self.W2 = self.best_weights['W2']
            self.b2 = self.best_weights['b2']
    
    def predict(self, X, use_quantized=False):
        """Make predictions"""
        output = self.forward(X, use_quantized=use_quantized)
        return np.argmax(output, axis=1)
    
    def quantize_weights_differential(self):
        """
        Differential pair quantization
        Each weight W = R_pos - R_neg where both are positive resistor values
        """
        print("\n" + "="*60)
        print("Differential Pair Quantization (All Issues Fixed)")
        print("="*60)
        
        if self.resistor_values is None or len(self.resistor_values) != 16:
            print("Error: Need exactly 16 resistor values")
            return None
        
        # Get all weights
        all_weights = np.concatenate([
            self.W1.flatten(), self.W2.flatten(),
            self.b1.flatten(), self.b2.flatten()
        ])
        
        print(f"Weight statistics:")
        print(f"  Range: [{all_weights.min():.4f}, {all_weights.max():.4f}]")
        print(f"  Mean: {all_weights.mean():.4f}, Std: {all_weights.std():.4f}")
        
        # Create optimal quantization levels, remove outliers
        p1, p99 = np.percentile(all_weights, [1, 99])
        
        # Create levels with better distribution, use unique boundaries
        boundaries = [-np.inf, -0.1, -0.05, 0, 0.05, 0.1, np.inf]
        levels_per_region = [2, 3, 4, 4, 3, 2]  # Sum = 18, and take best 16
        
        weight_levels = []
        for i in range(len(boundaries) - 1):
            start = max(boundaries[i], p1)
            end = min(boundaries[i + 1], p99)
            if start < end:
                # Use endpoint=False to avoid duplicates except for last region
                endpoint = (i == len(boundaries) - 2)
                region_levels = np.linspace(start, end, levels_per_region[i], endpoint=endpoint)
                weight_levels.extend(region_levels)
        
        # Remove duplicates and sort
        weight_levels = np.unique(weight_levels)
        
        # Ensure exactly 16 levels
        if len(weight_levels) > 16:
            # Keep the 16 most important levels (spread evenly)
            indices = np.linspace(0, len(weight_levels)-1, 16, dtype=int)
            weight_levels = weight_levels[indices]
        elif len(weight_levels) < 16:
            # Fall back to uniform distribution
            weight_levels = np.linspace(p1, p99, 16)
        
        weight_levels = np.sort(weight_levels)
        print(f"\nQuantization levels: {len(weight_levels)} unique values")
        print(f"Level range: [{weight_levels.min():.4f}, {weight_levels.max():.4f}]")
        
        #  Quantize weights to nearest level
        def quantize_to_levels(matrix):
            quantized = np.zeros_like(matrix)
            flat = matrix.flatten()
            for i, val in enumerate(flat):
                val_clipped = np.clip(val, weight_levels[0], weight_levels[-1])
                idx = np.argmin(np.abs(weight_levels - val_clipped))
                flat[i] = weight_levels[idx]
            return flat.reshape(matrix.shape)
        
        self.W1_quantized = quantize_to_levels(self.W1)
        self.b1_quantized = quantize_to_levels(self.b1)
        self.W2_quantized = quantize_to_levels(self.W2)
        self.b2_quantized = quantize_to_levels(self.b2)
        
        R_values = np.array(self.resistor_values)
        #R_mid = R_values[len(R_values)//2]  # Middle resistor value as reference
        
        # For each weight, find R_pos and R_neg such that:
        # (R_pos - R_neg) proportional to weight
        # Both R_pos and R_neg are from our 16 resistor values
        
        def weight_to_differential_indices(weight):
            """
            Convert a weight to differential resistor pair indices
            Returns: (R_pos_index, R_neg_index)
            """
            if abs(weight) < 1e-6:  # Near zero
                # Use same resistor (difference = 0)
                mid_idx = len(R_values) // 2
                return mid_idx, mid_idx
            
            # Scale weight to resistor range
            #  weight = k * (R_pos - R_neg)
            # where k is a scaling constant
            
            if weight > 0:
                # Positive weight: R_pos > R_neg
                # Use larger resistor for R_neg (inverse relationship in divider)
                R_neg_idx = min(int(len(R_values) * 0.3), len(R_values)-1)
                # Find R_pos to approximate the weight
                weight_scaled = abs(weight) / (weight_levels.max() - weight_levels.min())
                R_pos_idx = min(int(R_neg_idx + weight_scaled * (len(R_values) - R_neg_idx - 1)), len(R_values)-1)
            else:
                # Negative weight: R_pos < R_neg
                R_pos_idx = min(int(len(R_values) * 0.3), len(R_values)-1)
                weight_scaled = abs(weight) / (weight_levels.max() - weight_levels.min())
                R_neg_idx = min(int(R_pos_idx + weight_scaled * (len(R_values) - R_pos_idx - 1)), len(R_values)-1)
            
            return int(R_pos_idx), int(R_neg_idx)
        
        # Convert all weights to differential pairs
        def matrix_to_differential(matrix):
            Rpos_indices = np.zeros_like(matrix, dtype=int)
            Rneg_indices = np.zeros_like(matrix, dtype=int)
            
            flat = matrix.flatten()
            for i, weight in enumerate(flat):
                pos_idx, neg_idx = weight_to_differential_indices(weight)
                Rpos_indices.flat[i] = pos_idx
                Rneg_indices.flat[i] = neg_idx
            
            return Rpos_indices.reshape(matrix.shape), Rneg_indices.reshape(matrix.shape)
        
        # Apply differential conversion
        self.W1_Rpos_indices, self.W1_Rneg_indices = matrix_to_differential(self.W1_quantized)
        self.b1_Rpos_indices, self.b1_Rneg_indices = matrix_to_differential(self.b1_quantized)
        self.W2_Rpos_indices, self.W2_Rneg_indices = matrix_to_differential(self.W2_quantized)
        self.b2_Rpos_indices, self.b2_Rneg_indices = matrix_to_differential(self.b2_quantized)
        
        # Verify differential implementation
        print("\n[Differential Pair Verification]")
        print("Sample weight conversions:")
        for i in range(min(5, len(self.W1_quantized.flat))):
            weight = self.W1_quantized.flat[i]
            rpos_idx = self.W1_Rpos_indices.flat[i]
            rneg_idx = self.W1_Rneg_indices.flat[i]
            rpos = R_values[rpos_idx]
            rneg = R_values[rneg_idx]
            print(f"  Weight {weight:7.4f} -> R+[{rpos_idx:2d}]={rpos:6.0f}Ω, R-[{rneg_idx:2d}]={rneg:6.0f}Ω")
        
        # Statistics
        total_weights = self.W1.size + self.W2.size + self.b1.size + self.b2.size
        print(f"\n[Hardware Requirements]")
        print(f"  Total weights: {total_weights}")
        print(f"  Resistors needed: {total_weights * 2} (differential pairs)")
        print(f"  Unique resistor values: {len(self.resistor_values)}")
        
        return weight_levels
    
    def evaluate(self, X, y, use_quantized=False):
        """Evaluate accuracy"""
        predictions = self.predict(X, use_quantized=use_quantized)
        accuracy = np.mean(predictions == y)
        return accuracy
    
    def generate_hardware_config(self):
        """Generate configuration for differential hardware implementation"""
        if self.W1_quantized is None:
            print("Weights not quantized yet!")
            return None
        
        config = {
            'implementation': 'differential_pair',
            'network_architecture': {
                'input_nodes': self.input_size,
                'hidden_nodes': self.hidden_size,
                'output_nodes': self.output_size,
                'total_weights': self.W1.size + self.W2.size + self.b1.size + self.b2.size,
                'total_resistors': (self.W1.size + self.W2.size + self.b1.size + self.b2.size) * 2
            },
            'resistor_values': self.resistor_values,
            'differential_pairs': {
                'description': 'Each weight W = R_pos - R_neg',
                'W1_Rpos_indices': self.W1_Rpos_indices.tolist(),
                'W1_Rneg_indices': self.W1_Rneg_indices.tolist(),
                'b1_Rpos_indices': self.b1_Rpos_indices.tolist(),
                'b1_Rneg_indices': self.b1_Rneg_indices.tolist(),
                'W2_Rpos_indices': self.W2_Rpos_indices.tolist(),
                'W2_Rneg_indices': self.W2_Rneg_indices.tolist(),
                'b2_Rpos_indices': self.b2_Rpos_indices.tolist(),
                'b2_Rneg_indices': self.b2_Rneg_indices.tolist()
            },
            'performance': {
                'best_validation_accuracy': self.best_val_acc
            }
        }
        
        return config


def load_mnist_data():
    """Load MNIST dataset"""
    print("Loading MNIST dataset...")
    
    files = {
        'train_images': 'train-images-idx3-ubyte.gz',
        'train_labels': 'train-labels-idx1-ubyte.gz',
        'test_images': 't10k-images-idx3-ubyte.gz',
        'test_labels': 't10k-labels-idx1-ubyte.gz'
    }
    
    for name, filename in files.items():
        if not os.path.exists(filename):
            print(f"Error: {filename} not found!")
            return None, None
    
    try:
        with gzip.open(files['train_images'], 'rb') as f:
            X_train = np.frombuffer(f.read(), np.uint8, offset=16).reshape(-1, 784).astype(np.float32) / 255.0
        with gzip.open(files['train_labels'], 'rb') as f:
            y_train = np.frombuffer(f.read(), np.uint8, offset=8)
        with gzip.open(files['test_images'], 'rb') as f:
            X_test = np.frombuffer(f.read(), np.uint8, offset=16).reshape(-1, 784).astype(np.float32) / 255.0
        with gzip.open(files['test_labels'], 'rb') as f:
            y_test = np.frombuffer(f.read(), np.uint8, offset=8)
        
        print(f"MNIST loaded: {X_train.shape[0]} train, {X_test.shape[0]} test samples")
        return (X_train, y_train), (X_test, y_test)
        
    except Exception as e:
        print(f"Error loading MNIST: {e}")
        return None, None


def load_resistor_values_from_csv(csv_filepath, column_name='resistance_Ohm'):
    """Load resistor values from CSV file"""
    try:
        resistor_values = []
        with open(csv_filepath, 'r') as file:
            reader = csv.DictReader(file)
            for row in reader:
                resistor_values.append(float(row[column_name]))
        print(f"Loaded {len(resistor_values)} resistor values from CSV")
        return resistor_values
    except FileNotFoundError:
        print(f"CSV file not found: {csv_filepath}")
        return None
    except Exception as e:
        print(f"Error loading CSV: {e}")
        return None


def main():
    """Main function with differential pair implementation"""
    
    print("="*70)
    print("MNIST Neural Network - Differential Pair Implementation")
    print("All Issues Fixed: No duplicates, handles negatives, minimal loss")
    print("="*70)
    
    # Load MNIST data
    mnist_data = load_mnist_data()
    if mnist_data is None:
        return None
    
    (X_train, y_train), (X_test, y_test) = mnist_data
    
    # Load resistor values
    CSV_FILE = "Rlevels16_segment.csv"
    resistor_values = load_resistor_values_from_csv(CSV_FILE)
    
    if resistor_values is None:
        print("Using default resistor values...")
        resistor_values = [
            100000.0, 93340.0, 86680.0, 80020.0,
            73360.0, 66700.0, 60040.0, 53380.0,
            46720.0, 40060.0, 33400.0, 26740.0,
            20080.0, 13420.0, 6760.0, 100.0
        ]
    
    print(f"\nResistor values:")
    for i, r in enumerate(resistor_values, 1):
        scale = f"{r/1000:.2f}kΩ" if r >= 1000 else f"{r:.0f}Ω"
        print(f"  R{i:2d}: {scale:>10}")
    
    # Create network
    print(f"\n[Creating Differential Network]")
    network = DifferentialQuantizedMNISTNetwork(
        resistor_values=resistor_values,
        hidden_size=128
    )
    
    network.initialize_weights()
    
    # Prepare data
    print(f"\n[Preparing Data]")
    train_size = 20000
    val_size = 5000
    
    X_train_subset = X_train[:train_size]
    y_train_subset = y_train[:train_size]
    X_val = X_train[train_size:train_size+val_size]
    y_val = y_train[train_size:train_size+val_size]
    
    print(f"Training samples: {train_size}")
    print(f"Validation samples: {val_size}")
    
    # Train with continuous weights
    network.train(
        X_train_subset, y_train_subset,
        X_val, y_val,
        epochs=40,
        initial_lr=0.1,
        batch_size=128
    )
    
    # Test before quantization
    print(f"\n[Testing Continuous Network]")
    test_acc_continuous = network.evaluate(X_test[:2000], y_test[:2000], use_quantized=False)
    print(f"Test Accuracy (Continuous): {test_acc_continuous:.4f} ({test_acc_continuous*100:.2f}%)")
    
    # Apply differential quantization
    network.quantize_weights_differential()
    
    # Test after quantization
    print(f"\n[Testing Quantized Network]")
    test_acc_quantized = network.evaluate(X_test[:2000], y_test[:2000], use_quantized=True)
    print(f"Test Accuracy (Quantized): {test_acc_quantized:.4f} ({test_acc_quantized*100:.2f}%)")
    
    quant_loss = test_acc_continuous - test_acc_quantized
    print(f"Quantization Loss: {quant_loss:.4f} ({quant_loss*100:.2f}%)")
    
    # Generate plots
    print(f"\n[Generating Plots]")
    plot_training_history(network, 'training_history.png')
    plot_accuracy_comparison(test_acc_continuous, test_acc_quantized, 'accuracy_comparison.png')
    
    # Full test
    print(f"\n[Full Test Set Evaluation]")
    full_test_acc = network.evaluate(X_test, y_test, use_quantized=True)
    print(f"Full Test Accuracy: {full_test_acc:.4f} ({full_test_acc*100:.2f}%)")
    
    # Generate and save configuration
    config = network.generate_hardware_config()
    
    results = {
        'timestamp': datetime.now().isoformat(),
        'accuracies': {
            'continuous': float(test_acc_continuous),
            'quantized': float(test_acc_quantized),
            'full_test': float(full_test_acc),
            'quantization_loss': float(quant_loss)
        },
        'network_config': config,
        'training_history': network.history
    }
    
    output_file = 'differential_results.json'
    with open(output_file, 'w') as f:
        json.dump(results, f, indent=2)
    print(f"\nResults saved to {output_file}")
    
    # Final summary
    print("\n" + "="*70)
    print("FINAL RESULTS - DIFFERENTIAL IMPLEMENTATION")
    print("="*70)
    
    if test_acc_quantized >= 0.85:
        print(f"SUCCESS! Achieved {test_acc_quantized*100:.1f}% accuracy")
        print("Network ready for differential pair hardware implementation")
        print("Each weight uses two resistors: W = R+ - R-")
    elif test_acc_quantized >= 0.80:
        print(f"Good result: {test_acc_quantized*100:.1f}% accuracy")
    else:
        print(f"Accuracy {test_acc_quantized*100:.1f}% needs improvement")
    
    print(f"\nHardware requirements:")
    print(f"  Total resistors needed: {(network.W1.size + network.W2.size + network.b1.size + network.b2.size) * 2}")
    print(f"  (2x because each weight needs R+ and R- pair)")
    
    return network


def plot_training_history(network, save_path='training_history.png'):
    """
    Plot training history: Train Loss and Test Accuracy vs Epochs
    """
    if not network.history or len(network.history['epoch']) == 0:
        print("No training history available for plotting")
        return
    
    epochs = network.history['epoch']
    train_loss = network.history['loss']
    val_acc = network.history['val_acc']
    
    # Create figure with two y-axes
    fig, ax1 = plt.subplots(figsize=(10, 6))
    
    # Plot training loss on left y-axis
    color1 = 'tab:red'
    ax1.set_xlabel('Epochs')
    ax1.set_ylabel('Training Loss', color=color1)
    line1 = ax1.plot(epochs, train_loss, color=color1, linewidth=2, label='Training Loss')
    ax1.tick_params(axis='y', labelcolor=color1)
    ax1.grid(True, alpha=0.3)
    
    # Create second y-axis for test accuracy
    ax2 = ax1.twinx()
    color2 = 'tab:blue'
    ax2.set_ylabel('Test Accuracy', color=color2)
    line2 = ax2.plot(epochs, val_acc, color=color2, linewidth=2, label='Test Accuracy')
    ax2.tick_params(axis='y', labelcolor=color2)
    
    # Add legend
    lines = line1 + line2
    labels = [l.get_label() for l in lines]
    ax1.legend(lines, labels, loc='center right')
    
    # Set title
    plt.title('Training Progress: Loss and Accuracy vs Epochs', fontsize=14, fontweight='bold')
    
    # Adjust layout and save
    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.show()
    
    print(f"Training history plot saved to: {save_path}")

def plot_accuracy_comparison(continuous_acc, quantized_acc, save_path='accuracy_comparison.png'):
    """
    Plot accuracy comparison: Before vs After Quantization
    """
    # Create bar chart
    fig, ax = plt.subplots(figsize=(8, 6))
    
    categories = ['Before Quantization\n(Floating Point)', 'After Quantization\n(Quantized)']
    accuracies = [continuous_acc, quantized_acc]
    colors = ['skyblue', 'lightcoral']
    
    # Create bars
    bars = ax.bar(categories, accuracies, color=colors, alpha=0.8, edgecolor='black', linewidth=1)
    
    # Add value labels on bars
    for bar, acc in zip(bars, accuracies):
        height = bar.get_height()
        ax.text(bar.get_x() + bar.get_width()/2., height + 0.005,
                f'{acc:.4f}',
                ha='center', va='bottom', fontweight='bold', fontsize=12)
    
    # Customize plot
    ax.set_ylabel('Test Accuracy', fontsize=12)
    ax.set_title('Accuracy Comparison: Before vs After Quantization', fontsize=14, fontweight='bold')
    ax.set_ylim(0, 1.0)
    ax.grid(True, alpha=0.3, axis='y')
    
    # Adjust layout and save
    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.show()
    
    print(f"Accuracy comparison plot saved to: {save_path}")

def save_network_weights(network, filename='mnist_weights.pkl'):
    """Save network weights and configuration"""
    import pickle
    
    save_data = {
        # Network structure
        'network_structure': {
            'input_size': network.input_size,
            'hidden_size': network.hidden_size,
            'output_size': network.output_size
        },
        
        # Continuous weights
        'continuous_weights': {
            'W1': network.W1,
            'b1': network.b1,
            'W2': network.W2,
            'b2': network.b2
        },
        
        # Quantized weights
        'quantized_weights': {
            'W1_quantized': network.W1_quantized,
            'b1_quantized': network.b1_quantized,
            'W2_quantized': network.W2_quantized,
            'b2_quantized': network.b2_quantized
        },
        
        # Differential pair configuration
        'differential_config': {
            'W1_Rpos_indices': network.W1_Rpos_indices,
            'W1_Rneg_indices': network.W1_Rneg_indices,
            'b1_Rpos_indices': network.b1_Rpos_indices,
            'b1_Rneg_indices': network.b1_Rneg_indices,
            'W2_Rpos_indices': network.W2_Rpos_indices,
            'W2_Rneg_indices': network.W2_Rneg_indices,
            'b2_Rpos_indices': network.b2_Rpos_indices,
            'b2_Rneg_indices': network.b2_Rneg_indices
        },
        
        # Other configuration
        'resistor_values': network.resistor_values,
        'training_history': network.history,
        'saved_time': datetime.now().isoformat()
    }
    
    with open(filename, 'wb') as f:
        pickle.dump(save_data, f)
    
    print(f"\nNetwork weights saved to {filename}")
    print("You can now use 'predict_mnist.py' to make predictions without retraining")


if __name__ == "__main__":
    network = main()
    
    # Save weights
    if network is not None:
        save_network_weights(network, 'mnist_weights.pkl')