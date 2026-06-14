import numpy as np

class MENN:
    """
    Modified Elman Neural Network (MENN)
    Based on the architecture for nonlinear dynamic system identification 
    where context nodes possess internal self-feedback loops.
    """
    def __init__(self, input_dim: int = 2, hidden_size: int = 10, output_dim: int = 1, lr: float = 0.01):
        self.input_dim = input_dim
        self.hidden_size = hidden_size
        self.output_dim = output_dim
        self.lr = lr
        
        # Self-feedback gain for the modified context layer
        self.alpha = 0.5 
        
        # Initialize trainable weights (Xavier-like initialization)
        np.random.seed(42)
        self.w_ih = np.random.uniform(-0.1, 0.1, (input_dim, hidden_size))  # Input to Hidden
        self.w_ch = np.random.uniform(-0.1, 0.1, (hidden_size, hidden_size)) # Context to Hidden
        self.w_ho = np.random.uniform(-0.1, 0.1, (hidden_size, output_dim))  # Hidden to Output
        
        self.b_h = np.zeros(hidden_size)
        self.b_o = np.zeros(output_dim)
        
        # State trackers
        self.h_prev = np.zeros(hidden_size)
        self.c_prev = np.zeros(hidden_size)

    def reset_state(self):
        """Clears the recurrent context memory between training epochs."""
        self.h_prev = np.zeros(self.hidden_size)
        self.c_prev = np.zeros(self.hidden_size)

    def sigmoid(self, x):
        return 1 / (1 + np.exp(-np.clip(x, -500, 500)))

    def d_sigmoid(self, x):
        s = self.sigmoid(x)
        return s * (1 - s)

    def forward(self, x: np.ndarray) -> tuple:
        """
        Forward Pass for MENN.
        Context layer update: C(k) = alpha * C(k-1) + H(k-1)
        """
        # Modified context layer calculation
        c_k = self.alpha * self.c_prev + self.h_prev
        
        # Hidden layer activation
        h_input = np.dot(x, self.w_ih) + np.dot(c_k, self.w_ch) + self.b_h
        h_k = self.sigmoid(h_input)
        
        # Output layer activation (Linear)
        y_pred = np.dot(h_k, self.w_ho) + self.b_o
        
        return y_pred, h_k, c_k, h_input

    def backward(self, x: np.ndarray, y_true: float, y_pred: float, h_k: np.ndarray, c_k: np.ndarray, h_input: np.ndarray):
        """
        Back-Propagation Through Time (BPTT) step for the MENN.
        """
        err = y_true - y_pred
        
        # Output layer gradients
        d_wo = self.lr * err * h_k.reshape(-1, 1)
        d_bo = self.lr * err
        
        # Hidden layer gradients
        err_h = err * self.w_ho.flatten() * self.d_sigmoid(h_input)
        
        d_wi = self.lr * np.outer(x, err_h)
        d_wch = self.lr * np.outer(c_k, err_h)
        d_bh = self.lr * err_h
        
        # Apply updates
        self.w_ho += d_wo
        self.b_o += d_bo
        self.w_ih += d_wi
        self.w_ch += d_wch
        self.b_h += d_bh
        
        # Shift time states
        self.c_prev = c_k.copy()
        self.h_prev = h_k.copy()