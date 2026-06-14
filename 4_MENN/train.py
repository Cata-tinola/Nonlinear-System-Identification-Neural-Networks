import numpy as np
import matplotlib.pyplot as plt
from model import MENN

def generate_nonlinear_system_data(N: int = 500):
    """Generates synthetic nonlinear dynamic plant data."""
    u = np.sin(np.linspace(0, 10 * np.pi, N))
    y = np.zeros(N)
    
    # Nonlinear Auto-Regressive system dynamics
    for k in range(2, N):
        y[k] = (y[k-1] * y[k-2] * (y[k-1] + 2.5)) / (1 + y[k-1]**2 + y[k-2]**2) + u[k-1]
        
    return u, y

def prepare_data(u, y):
    """Formats sequences for recurrent input: [u(k), y(k-1)]"""
    X, Y_target = [], []
    for k in range(1, len(u)):
        X.append(np.array([u[k], y[k-1]]))
        Y_target.append(y[k])
    return np.array(X), np.array(Y_target)

if __name__ == "__main__":
    # --- 1. DATA PREPARATION ---
    u_data, y_data = generate_nonlinear_system_data(500)
    X, Y = prepare_data(u_data, y_data)
    
    # Split into Train and Test
    split = 400
    X_train, Y_train = X[:split], Y[:split]
    X_test, Y_test = X[split:], Y[split:]

    # --- 2. INITIALIZATION ---
    model = MENN(input_dim=2, hidden_size=8, output_dim=1, lr=0.02)
    epochs = 300
    loss_history = []

    # --- 3. TRAINING LOOP ---
    print("Starting MENN Training Pipeline...")
    for epoch in range(epochs):
        epoch_loss = 0.0
        model.reset_state()
        
        for x_t, y_t in zip(X_train, Y_train):
            # Forward pass
            y_pred, h_k, c_k, h_input = model.forward(x_t)
            
            # Loss calculation
            loss = 0.5 * (y_t - y_pred[0])**2
            epoch_loss += loss
            
            # Backward pass
            model.backward(x_t, y_t, y_pred[0], h_k, c_k, h_input)
            
        avg_loss = epoch_loss / len(X_train)
        loss_history.append(avg_loss)
        
        if (epoch + 1) % 20 == 0:
            print(f"Epoch {epoch + 1:03d} | Loss: {avg_loss:.6f}")

    # --- 4. VALIDATION & TESTING ---
    print("\nRunning Validation Generalization...")
    model.reset_state()
    predictions = []
    
    for x_t in X_test:
        y_pred, _, _, _ = model.forward(x_t)
        predictions.append(y_pred[0])

    # --- 5. VISUALIZATION ---
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(12, 8))
    
    # Loss Curve
    ax1.plot(loss_history, color='purple', lw=2)
    ax1.set_title('MENN Training Convergence (MSE)')
    ax1.set_xlabel('Epochs')
    ax1.set_ylabel('Loss')
    ax1.grid(True, linestyle='--')
    
    # Tracking Response
    ax2.plot(Y_test, label='Actual Target ($y_k$)', color='black', linestyle='dashed', lw=1.5)
    ax2.plot(predictions, label='MENN Predicted Output', color='orange', lw=2)
    ax2.set_title('MENN System Identification Validation')
    ax2.set_xlabel('Time Step ($k$)')
    ax2.set_ylabel('System Output')
    ax2.legend()
    ax2.grid(True, linestyle='--')
    
    plt.tight_layout()
    plt.savefig('menn_tracking_results.png', dpi=300)
    print("\nExecution Complete. Graphical records saved to 'menn_tracking_results.png'")
    plt.show()