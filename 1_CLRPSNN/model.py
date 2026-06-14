import numpy as np

class CLRPSNN:
    """
    Context-Layered Recurrent Pi-Sigma Neural Network (CLRPSNN)
    As proposed by Rajesh Kumar (2022) for nonlinear system identification.
    """
    def __init__(self, input_dim: int = 3, hidden_size: int = 3, lr: float = 0.00005):
        self.input_dim = input_dim
        self.hidden_size = hidden_size
        self.lr = lr
        
        # Initialize trainable parameters randomly in the interval [-0.5, 0.5]
        np.random.seed(42)  # Ensuring structural reproducibility
        self.wh = np.random.uniform(-0.5, 0.5, (input_dim, hidden_size))
        self.wc = np.random.uniform(-0.5, 0.5, (hidden_size, hidden_size))
        self.wb = np.random.uniform(-0.5, 0.5, hidden_size)
        
        # Recurrent state context tracker
        self.s_prev = np.zeros(hidden_size)

    def reset_state(self):
        """Resets the context layer activations between epochs."""
        self.s_prev = np.zeros(self.hidden_size)

    def forward(self, X: np.ndarray) -> tuple:
        """
        Computes the forward pass.
        Induced field: V_u(k) = X @ Wh + S_prev @ Wc - Wb
        Output activation: Y_pred = Product over all elements of V
        """
        s = np.dot(X, self.wh) + np.dot(self.s_prev, self.wc) - self.wb
        y_pred = np.prod(s)
        return y_pred, s

    def update_parameters_asynchronous(self, X: np.ndarray, y_true: float, y_pred: float, s: np.ndarray):
        """
        Updates network weights asynchronously using gradient descent.
        Following the paper, weight clusters for each hidden neuron are evaluated 
        sequentially to preserve gradient direction integrity against high-order cross terms.
        """
        err = y_true - y_pred
        
        for i in range(self.hidden_size):
            # Compute partial derivative modifier delta = Product_{w != i} s[w]
            delta = 1.0
            for w in range(self.hidden_size):
                if w != i:
                    delta *= s[w]
            
            # Asynchronous parameter delta update execution
            self.wh[:, i] += self.lr * err * delta * X
            self.wc[:, i] += self.lr * err * delta * self.s_prev
            self.wb[i] -= self.lr * err * delta
            
        # Update system memory tracking arrays
        self.s_prev = s.copy()