import numpy as np

class RCLRBFNN:
    """
    Recurrent Context Layered Radial Basis Function Neural Network (RCLRBFNN)
    As proposed by Rajesh Kumar (2024) for nonlinear dynamical system identification.
    """
    def __init__(self, input_dim: int = 2, hidden_size: int = 5, lr: float = 0.005):
        self.input_dim = input_dim
        self.hidden_size = hidden_size
        self.lr = lr
        
        # Initialize trainable parameters
        np.random.seed(42)  # Ensuring structural reproducibility
        
        # RBF Centers and Gaussian Widths (spread)
        self.centers = np.random.uniform(-1.0, 1.0, (hidden_size, input_dim))
        self.sigmas = np.ones(hidden_size) * 0.5
        
        # Network Weights
        self.w_out = np.random.uniform(-0.5, 0.5, hidden_size)
        self.w_ctx = np.random.uniform(-0.5, 0.5, hidden_size)
        self.bias = np.random.uniform(-0.5, 0.5)
        
        # Recurrent state context tracker (delayed hidden node outputs)
        self.h_prev = np.zeros(hidden_size)

    def reset_state(self):
        """Resets the context layer delayed signals between epochs."""
        self.h_prev = np.zeros(self.hidden_size)

    def forward(self, x: np.ndarray) -> tuple:
        """
        Computes the forward pass.
        1. RBF hidden layer activations (Gaussian)
        2. Context layer activations (tanh of delayed hidden outputs)
        3. Linear output combination
        """
        h = np.zeros(self.hidden_size)
        for i in range(self.hidden_size):
            dist_sq = np.sum((x - self.centers[i]) ** 2)
            h[i] = np.exp(-dist_sq / (2 * self.sigmas[i] ** 2))
            
        # Context layer applies tangent hyperbolic transformation to unit-delayed outputs
        ctx = np.tanh(self.h_prev)
        
        # Final output node
        y_pred = np.dot(h, self.w_out) + np.dot(ctx, self.w_ctx) + self.bias
        return y_pred, h, ctx

    def update_parameters(self, x: np.ndarray, y_true: float, y_pred: float, h: np.ndarray, ctx: np.ndarray):
        """
        Updates network weights, centers, and spreads using the 
        Dynamic Back-Propagation (DBP) method.
        """
        err = y_true - y_pred
        
        # 1. Update Linear Weights & Bias
        self.w_out += self.lr * err * h
        self.w_ctx += self.lr * err * ctx
        self.bias += self.lr * err
        
        # 2. Update RBF Centers and Spreads (Sigmas)
        for i in range(self.hidden_size):
            # Gradient chain rule term for the hidden layer
            common_grad = self.lr * err * self.w_out[i] * h[i]
            
            diff = x - self.centers[i]
            
            # Center update
            self.centers[i] += common_grad * (diff / (self.sigmas[i] ** 2))
            
            # Sigma update
            dist_sq = np.sum(diff ** 2)
            self.sigmas[i] += common_grad * (dist_sq / (self.sigmas[i] ** 3))
            
        # 3. Step forward the recurrent context memory
        self.h_prev = h.copy()