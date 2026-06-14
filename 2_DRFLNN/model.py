import numpy as np

class DRFLNN:
    """
    Dynamic Recurrent Functional Link Neural Network (DRFLNN)
    As proposed by Rajesh Kumar & Smriti Srivastava (2021) for nonlinear system identification.
    """
    def __init__(self, input_dim: int = 5, expansion_order: int = 3, lr: float = 0.001):
        self.input_dim = input_dim
        self.expansion_order = expansion_order
        self.lr = lr
        self.expanded_dim = input_dim * expansion_order
        
        # Initialize trainable parameters
        np.random.seed(42)  # Ensuring structural reproducibility
        self.w_ex = np.random.randn(self.expanded_dim)
        self.w_d = np.random.randn()
        self.a = np.random.randn(input_dim)
        
        # Recurrent state context tracker (y_p)
        self.y_p = 1.0 

    def hermite_expansion(self, x: np.ndarray) -> np.ndarray:
        """
        Expands the input vector using the first 3 Hermite polynomials:
        H0(x) = 1, H1(x) = 2x, H2(x) = 4x^2 - 2
        """
        expanded = []
        for xi in x:
            expanded.extend([1.0, 2.0 * xi, 4.0 * (xi ** 2) - 2.0])
        return np.array(expanded)

    def reset_state(self):
        """Resets the delayed context state between sequence evaluations."""
        self.y_p = 1.0

    def forward(self, x: np.ndarray) -> tuple:
        """
        Computes the forward pass.
        y_cal = (r_ex @ w_ex) + (w_d * y_p) + (r @ a)
        """
        x_ex = self.hermite_expansion(x)
        y_pred = np.dot(x_ex, self.w_ex) + (self.w_d * self.y_p) + np.dot(x, self.a)
        return y_pred, x_ex

    def update_parameters(self, x: np.ndarray, x_ex: np.ndarray, y_true: float, y_pred: float):
        """
        Updates network weights using the Dynamic Back-Propagation (DBP) method 
        via the gradient descent approach.
        """
        err = y_true - y_pred
        
        # Parameter update equations
        self.w_ex += self.lr * err * x_ex
        self.w_d += self.lr * err * self.y_p
        self.a += self.lr * err * x
        
        # Update system memory tracking
        self.y_p = y_pred