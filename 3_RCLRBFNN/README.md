# Recurrent Context Layered Radial Basis Function Neural Network (RCLRBFNN)

This repository contains a clean, from-scratch Python implementation of the **RCLRBFNN** architecture, designed for modeling and identifying complex nonlinear dynamical systems. 

This implementation is directly modeled after the architecture proposed in the *Neurocomputing (2024)* research paper:
> **"Recurrent context layered radial basis function neural network for the identification of nonlinear dynamical systems"**

---

## Architectural Overview

While standard Radial Basis Function Networks (RBFNNs) are excellent at static functional approximations, they struggle with temporal, dynamic systems. This network solves that by introducing a **Recurrent Context Layer**.

### Key Network Features:
1. **Gaussian Radial Basis Hidden Layer:** Maps inputs to a high-dimensional space based on their distance from learned centers.
2. **Context Layer ($\tanh$ Activation):** The network captures the unit-delayed outputs ($h(k-1)$) of the hidden layer and passes them through a Tangent Hyperbolic transformation to create stable, short-term memory structures.
3. **Dynamic Back-Propagation (DBP):** A gradient descent algorithm that simultaneously updates the output weights, context weights, RBF centers, and Gaussian spreads (widths) over time.

---

## How to Execute

### 1. Install Dependencies
Ensure you have Python installed, then install the numerical processing and plotting libraries:
```bash
pip install -r requirements.txt

# To run
python train.py