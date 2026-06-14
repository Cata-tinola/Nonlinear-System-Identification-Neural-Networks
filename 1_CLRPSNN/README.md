# Context-Layered Recurrent Pi-Sigma Neural Network (CLRPSNN)

This repository provides a production-grade, object-oriented implementation of the **Context-Layered Recurrent Pi-Sigma Neural Network (CLRPSNN)** based on the architectural criteria established in the Elsevier research paper:

> **"A Lyapunov-stability-based context-layered recurrent pi-sigma neural network for the identification of nonlinear systems"**  
> *Applied Soft Computing (Volume 122, 2022)*

---

## Architectural Overview

The network addresses the limitations of standard higher-order neural layers when approximating tracking paths inside unstable or complex dynamic behaviors by adding a **recurrent context tracking layers**.

### Network Core Formulations

1. **Hidden Layer Activation Block ($V_u(k)$):**
   $$V_u(k) = \left( \sum_{j=1}^{m} x_j(k)w_{ju}^i(k) \right) + \left( \sum_{j=1}^{n} S_j(k-1)w_{ju}^c(k) \right) - w_u^b(k)$$

2. **Multiplier Activation Unit Output ($P(k)$):**
   $$P(k) = \prod_{i=1}^{h} S_i(k)$$

3. **Asynchronous Backpropagation Engine:**
   Weights belonging to individual hidden neurons are sequentially modified block-by-block during iterations instead of concurrently to prevent high-order cross-terms from distorting the direction of steepest descent.

---

## Performance Records

The execution model builds a verification target trajectory tracking pipeline corresponding directly to **Example 1** from the reference paper:

### System Metrics Verification
* **Training Convergence Target Epochs:** `500`
* **Optimizer Configuration:** Asynchronous Stochastic Gradient Descent Engine

---

## Installation & Environment Layout

### Local Setup
Ensure a clean virtual python terminal tracking pipeline is established prior to initialization:

```bash
# Clone the repository setup
git clone [https://github.com/YOUR_USERNAME/CLRPSNN-System-Identification.git](https://github.com/YOUR_USERNAME/CLRPSNN-System-Identification.git)
cd CLRPSNN-System-Identification

# Install production dependencies
pip install -r requirements.txt

# To run
python train.py