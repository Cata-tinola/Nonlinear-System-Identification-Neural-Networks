# Advanced Neural Architectures for Nonlinear System Identification

This repository contains a collection of from-scratch Python implementations of advanced Recurrent Neural Networks (RNNs) and Higher-Order Neural Networks. 

The primary focus of this project is applying machine learning to complex control engineering problems—specifically, the identification, modeling, and tracking of nonlinear dynamical systems and Multiple-Input Multiple-Output (MIMO) plants. 

By building these architectures from the ground up, this repository demonstrates a deep understanding of matrix calculus, gradient flow, and custom backpropagation algorithms (such as Dynamic Back-Propagation and Back-Propagation Through Time).

---

## 📂 Architectures Implemented

This repository is organized into five main modules, representing four distinct research methodologies and one deep learning fundamentals showcase:

### 1. [CLRPSNN](./1_CLRPSNN) (Context-Layered Recurrent Pi-Sigma Neural Network)
* **Reference:** *Applied Soft Computing (2022)*
* **Focus:** Introduces a context layer to the standard Pi-Sigma network to handle temporal dynamics.
* **Key Implementation:** Asynchronous backpropagation engine that updates hidden neuron weight clusters sequentially to preserve gradient direction integrity.

### 2. [DRFLNN](./2_DRFLNN) (Dynamic Recurrent Functional Link Neural Network)
* **Reference:** *Neural Computing and Applications (2021)*
* **Focus:** Replaces standard hidden layers with Hermite Polynomial functional expansions while maintaining a delayed self-feedback loop.
* **Key Implementation:** Dynamic Back-Propagation (DBP) accounting for tracking delays.

### 3. [RCLRBFNN](./3_RCLRBFNN) (Recurrent Context Layered Radial Basis Function Neural Network)
* **Reference:** *Neurocomputing (2024)*
* **Focus:** Enhances standard RBF networks by capturing unit-delayed outputs of the Gaussian hidden layer, passing them through a Tangent Hyperbolic ($tanh$) transformation to create stable, short-term memory structures.
* **Key Implementation:** Simultaneous Dynamic Back-Propagation (DBP) updating linear weights, context weights, RBF centers, and Gaussian spreads over time.

### 4. [MENN](./4_MENN) (Modified Elman Neural Network)
* **Reference:** *Neural Predictive Controller Research (2012)*
* **Focus:** Enhances the traditional Elman network by introducing internal self-feedback loops ($\alpha$) within the context nodes themselves, allowing for a fading memory of multiple past states.
* **Key Implementation:** Custom Back-Propagation Through Time (BPTT) logic built entirely in NumPy.

### 5. [LSTM Backpropagation From Scratch](./5_LSTM_Manual_BP)
* **Focus:** Demonstrating a foundational mathematical understanding of LSTM by manually deriving the Backward Pass without relying on framework black-boxes.
* **Key Implementation:** A pure-tensor calculus derivation of Backpropagation Through Time (BPTT) for a single epoch. The code explicitly calculates gradients for all gates ($dW_f$, $dW_i$, $dW_c$, $dW_o$) and uses a custom verification function to prove mathematical equivalence against PyTorch's internal `autograd` engine.

---

## 🛠️ Core Technologies & Skills

* **Languages & Libraries:** Python, PyTorch, NumPy, Matplotlib
* **Machine Learning:** Recurrent Neural Networks (RNNs), LSTMs, Radial Basis Function Networks (RBFNN), Custom Parameter Initialization
* **Optimization Algorithms:** Dynamic Back-Propagation (DBP), Back-Propagation Through Time (BPTT), Asynchronous Parameter Updates, Gradient Descent Calculus
* **Domain Expertise:** Nonlinear Plant Modeling, System Identification, Auto-Regressive Dynamics

---

## 🚀 How to Use This Repository

Each sub-directory operates as an independent module with its own execution script and documentation. 

**1. Clone the repository:**
```bash
git clone [https://github.com/YOUR_USERNAME/Nonlinear-System-Identification-Neural-Networks.git](https://github.com/YOUR_USERNAME/Nonlinear-System-Identification-Neural-Networks.git)
cd Nonlinear-System-Identification-Neural-Networks
```
**2. Install global dependencies:**

```bash
pip install -r requirements.txt
```
**3. Run individual models:**
Navigate into any subfolder and execute the training script to watch the network dynamically learn and track the simulated plant data.

(Each script automatically generates a high-resolution .png graph visualizing the convergence loss and the system tracking response).