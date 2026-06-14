import numpy as np
import matplotlib.pyplot as plt
from model import CLRPSNN

def generate_example_1_data(num_samples: int = 901) -> tuple:
    """Generates synthetic processing data matching Example 1 of the paper."""
    r_k = np.zeros(num_samples)
    for k in range(num_samples):
        r = np.sin(np.pi * k / 45)
        if k >= 450:
            r = -1.05 * r
        r_k[k] = r

    y_k = [0.0, 0.0]
    for k in range(2, num_samples):
        fn = (y_k[k-1] * y_k[k-2] * (y_k[k-1] + 2.5))
        fd = (1 + y_k[k-1]**2 + y_k[k-2]**2)
        f = (fn / fd) + r_k[k]
        y_k.append(f)
        
    return r_k, np.array(y_k)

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

    y_new = [0.0, 0.0]
    for k in range(2, 1000):
        fn = (y_new[k-1] * y_new[k-2] * (y_new[k-1] + 2.5))
        fd = (1 + y_new[k-1]**2 + y_new[k-2]**2)
        f = (fn / fd) + r_vals[k]
        y_new.append(f)
        
    return r_vals, np.array(y_new)

def prepare_inputs(r_k: np.ndarray, y_k: np.ndarray, no: int) -> np.ndarray:
    """Slices historical execution steps into uniform feature sequences."""
    inputs = [[0.0, 0.0, 0.0], [0.0, 0.0, 0.0]]
    for k in range(2, no):
        t = [y_k[k-1], y_k[k-2], r_k[k]]
        inputs.append(t)
    return np.array(inputs)[1:]

if __name__ == "__main__":
    # --- PHASE 1: DATA PREPARATION ---
    epochs = 501
    r_train, y_raw = generate_example_1_data(901)
    inputs_train = prepare_inputs(r_train, y_raw, 901)
    y_train = y_raw[1:]

    # --- PHASE 2: INITIALIZATION ---
    model = CLRPSNN(input_dim=3, hidden_size=3, lr=0.00005)
    mse_history = np.zeros(epochs)

    # --- PHASE 3: TRAINING LOOP ---
    print("Starting Asynchronous Backpropagation Training Loop...")
    for epoch in range(epochs):
        mse = 0.0
        model.reset_state()
        
        for X, y_true in zip(inputs_train, y_train):
            y_pred, s = model.forward(X)
            err = y_true - y_pred
            mse += (err ** 2) / 2
            
            # Fire structural parameter adjustment modifications
            model.update_parameters_asynchronous(X, y_true, y_pred, s)
            
        mse_history[epoch] = mse / len(inputs_train)
        if epoch % 50 == 0:
            print(f"Epoch: {epoch:03d} | Training MSE: {mse_history[epoch]:.6f}")

    # --- PHASE 4: VALIDATION ---
    print("\nRunning Verification Tracking Generalization Pipeline...")
    r_val, y_val_true = generate_validation_data()
    inputs_val = prepare_inputs(r_val, y_val_true, 1000)
    
    y_val_preds = []
    model.reset_state()
    for x in inputs_val:
        y_pred, s = model.forward(x)
        y_val_preds.append(y_pred)
        model.s_prev = s.copy()

    # --- PHASE 5: PLOTTING ---
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(12, 8))
    
    ax1.plot(mse_history, color='crimson', lw=2)
    ax1.set_xlabel('Epochs')
    ax1.set_ylabel('Mean Squared Error')
    ax1.set_title('CLRPSNN Structural Convergence Curve')
    ax1.grid(True, linestyle=':')
    
    ax2.plot(y_val_true[1:], label='Desired Plant Dynamics', color='darkblue', lw=2)
    ax2.plot(y_val_preds, label='CLRPSNN Approximation Output', color='orange', lw=1.5, linestyle='--')
    ax2.set_xlabel('Time Instant ($k$)')
    ax2.set_ylabel('System Tracking Response')
    ax2.set_title('Validation Model Performance: System Identification Matching Profile')
    ax2.legend()
    ax2.grid(True, linestyle=':')
    
    plt.tight_layout()
    plt.savefig('performance_metrics.png', dpi=300)
    print("\nExecution Complete. Graphical metric tracking records stored to 'performance_metrics.png'")
    plt.show()