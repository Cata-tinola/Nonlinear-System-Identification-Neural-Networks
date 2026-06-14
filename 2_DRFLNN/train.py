import numpy as np
import matplotlib.pyplot as plt
from model import DRFLNN

def generate_example_1_data(num_samples: int = 1000) -> tuple:
    """Generates synthetic processing data matching Example 1 of the paper."""
    x = []
    for i in range(1, num_samples + 1):
        if i <= 300:
            x_k = np.sin(2 * np.pi * i / 250) + 0.5 * np.cos(i / 25)
        elif 300 < i <= 700:
            x_k = 0.2 * np.sin(2 * np.pi * i / 25) + np.cos(2 * np.pi * i / 250)
        else:
            x_k = np.sin(2 * np.pi * i / 250)
        x.append(float(x_k))
        
    y = [0.0, 1.0]
    for i in range(2, num_samples):
        y_k = 0.72 * y[i-1] + 0.025 * y[i-2] * x[i] + 0.001 * (x[i-1]**2) + 0.2 * x[i-2]
        y.append(y_k)
        
    return np.array(x), np.array(y)

def generate_validation_data() -> tuple:
    """Generates the multi-frequency verification track data."""
    r_vals = []
    for k in range(1000):
        if k <= 250:
            r_vals.append(np.sin((np.pi * k) / 25))
        elif k <= 500:
            r_vals.append(1.0)
        elif k <= 750:
            r_vals.append(-1.0)
        else:
            r_vals.append(0.3 * np.sin((np.pi * k) / 25) + 
                           0.1 * np.sin((np.pi * k) / 32) + 
                           0.6 * np.sin((np.pi * k) / 10))
    r_vals = np.array(r_vals)

    y_new = [0.0, 1.0]
    for i in range(2, 1000):
        y_k = 0.72 * y_new[i-1] + 0.025 * y_new[i-2] * r_vals[i] + 0.001 * (r_vals[i-1]**2) + 0.2 * r_vals[i-2]
        y_new.append(y_k)
        
    return r_vals, np.array(y_new)

def prepare_inputs(x: np.ndarray, y: np.ndarray) -> tuple:
    """Slices historical execution steps into uniform feature sequences."""
    inputs = []
    y_true = []
    for i in range(2, len(x)):
        inputs.append([x[i], x[i-1], x[i-2], y[i-1], y[i-2]])
        y_true.append(y[i])
    return np.array(inputs), np.array(y_true)

if __name__ == "__main__":
    # --- PHASE 1: DATA PREPARATION ---
    epochs = 500
    x_train, y_raw = generate_example_1_data(1000)
    inputs_train, y_train = prepare_inputs(x_train, y_raw)

    # --- PHASE 2: INITIALIZATION ---
    model = DRFLNN(input_dim=5, expansion_order=3, lr=0.001)
    mse_history = np.zeros(epochs)
    mae_history = np.zeros(epochs)

    # --- PHASE 3: TRAINING LOOP ---
    print("Starting Dynamic Back-Propagation Training Loop...")
    for epoch in range(epochs):
        mse = 0.0
        mae = 0.0
        model.reset_state()
        
        for X, y_true_val in zip(inputs_train, y_train):
            y_pred, x_ex = model.forward(X)
            err = y_true_val - y_pred
            
            mse += err ** 2
            mae += abs(err)
            
            # Update structural parameters
            model.update_parameters(X, x_ex, y_true_val, y_pred)
            
        mse_history[epoch] = mse / len(inputs_train)
        mae_history[epoch] = mae / len(inputs_train)
        
        if epoch % 50 == 0:
            print(f"Epoch: {epoch:03d} | Training MSE: {mse_history[epoch]:.6f} | MAE: {mae_history[epoch]:.6f}")

    # --- PHASE 4: VALIDATION ---
    print("\nRunning Verification Tracking Generalization Pipeline...")
    r_val, y_val_true = generate_validation_data()
    inputs_val, y_val_target = prepare_inputs(r_val, y_val_true)
    
    y_val_preds = []
    model.reset_state()
    for x_val in inputs_val:
        y_pred, _ = model.forward(x_val)
        y_val_preds.append(y_pred)
        model.y_p = y_pred

    # --- PHASE 5: PLOTTING ---
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(12, 10))
    
    ax1.plot(mse_history, label='MSE', color='crimson', lw=2)
    ax1.plot(mae_history, label='MAE', color='teal', lw=2)
    ax1.set_xlabel('Epochs')
    ax1.set_ylabel('Loss')
    ax1.set_title('DRFLNN Structural Convergence Curve')
    ax1.legend()
    ax1.grid(True, linestyle=':')
    
    ax2.plot(y_val_target, label='Desired Plant Dynamics', color='darkgreen', lw=2)
    ax2.plot(y_val_preds, label='DRFLNN Approximation Output', color='darkred', lw=2, linestyle='--')
    ax2.set_xlabel('Time Instant ($k$)')
    ax2.set_ylabel('System Tracking Response')
    ax2.set_title('Validation Model Performance: System Identification Matching Profile')
    ax2.legend()
    ax2.grid(True, linestyle=':')
    
    plt.tight_layout()
    plt.savefig('performance_metrics.png', dpi=300)
    print("\nExecution Complete. Graphical metric tracking records stored to 'performance_metrics.png'")
    plt.show()