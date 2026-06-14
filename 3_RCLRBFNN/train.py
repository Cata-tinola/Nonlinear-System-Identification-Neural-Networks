import numpy as np
import matplotlib.pyplot as plt
from model import RCLRBFNN

def generate_plant_data(num_samples: int = 600) -> tuple:
    """Generates synthetic processing data matching the nonlinear plant tracking scenarios."""
    r_k = []
    for i in range(num_samples):
        if i < 200:
            r = 0.3 * np.sin(np.pi * i / 25) + 0.1 * np.sin(np.pi * i / 32)
        elif i < 400:
            r = 0.5 * np.sin(np.pi * i / 25) + 0.5 * np.sin(np.pi * i / 10)
        else:
            r = np.sin(np.pi * i / 25)
        r_k.append(r)
    r_k = np.array(r_k)

    y_k = [0.0, 0.0]
    for i in range(2, num_samples):
        # Nonlinear dynamical system equation
        num = y_k[i-1] * y_k[i-2] * (y_k[i-1] + 2.5)
        den = 1 + y_k[i-1]**2 + y_k[i-2]**2
        f = (num / den) + r_k[i]
        y_k.append(f)
        
    return r_k, np.array(y_k)

def prepare_inputs(r_k: np.ndarray, y_k: np.ndarray) -> tuple:
    """Slices historical execution steps into uniform feature sequences [y(k-1), r(k)]."""
    inputs = []
    y_true = []
    for i in range(1, len(r_k)):
        inputs.append(np.array([y_k[i-1], r_k[i]]))
        y_true.append(y_k[i])
    return np.array(inputs), np.array(y_true)

if __name__ == "__main__":
    # --- PHASE 1: DATA PREPARATION ---
    epochs = 400
    r_data, y_raw = generate_plant_data(600)
    
    # Split into train (first 400) and validate (last 200)
    inputs_train, y_train = prepare_inputs(r_data[:400], y_raw[:400])
    inputs_val, y_val_true = prepare_inputs(r_data[400:], y_raw[400:])

    # --- PHASE 2: INITIALIZATION ---
    model = RCLRBFNN(input_dim=2, hidden_size=6, lr=0.1)
    mse_history = np.zeros(epochs)

    # --- PHASE 3: TRAINING LOOP ---
    print("Starting Dynamic Back-Propagation (DBP) Training Loop...")
    for epoch in range(epochs):
        mse = 0.0
        model.reset_state()
        
        for X, y_true_val in zip(inputs_train, y_train):
            y_pred, h, ctx = model.forward(X)
            err = y_true_val - y_pred
            mse += (err ** 2) / 2
            
            # Update parameters dynamically
            model.update_parameters(X, y_true_val, y_pred, h, ctx)
            
        mse_history[epoch] = mse / len(inputs_train)
        
        if epoch % 40 == 0:
            print(f"Epoch: {epoch:03d} | Training MSE: {mse_history[epoch]:.6f}")

    # --- PHASE 4: VALIDATION ---
    print("\nRunning Validation Generalization Pipeline...")
    y_val_preds = []
    model.reset_state()
    for x_val in inputs_val:
        y_pred, _, _ = model.forward(x_val)
        y_val_preds.append(y_pred)

    # --- PHASE 5: PLOTTING ---
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(10, 8))
    
    ax1.plot(mse_history, label='MSE', color='crimson', lw=2)
    ax1.set_xlabel('Epochs')
    ax1.set_ylabel('Mean Squared Error')
    ax1.set_title('RCLRBFNN Structural Convergence Curve')
    ax1.grid(True, linestyle=':')
    ax1.legend()
    
    ax2.plot(y_val_true, label='Desired Actual Dynamics', color='darkgreen', lw=2)
    ax2.plot(y_val_preds, label='RCLRBFNN Predicted Output', color='darkred', lw=2, linestyle='--')
    ax2.set_xlabel('Time Instant ($k$)')
    ax2.set_ylabel('System Response')
    ax2.set_title('Validation Performance: Unseen Data Tracking')
    ax2.legend()
    ax2.grid(True, linestyle=':')
    
    plt.tight_layout()
    plt.savefig('rclrbfnn_metrics.png', dpi=300)
    print("\nExecution Complete. Graphical records stored to 'rclrbfnn_metrics.png'")
    plt.show()