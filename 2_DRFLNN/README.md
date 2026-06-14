# Dynamic Recurrent Functional Link Neural Network (DRFLNN)

This repository provides a production-grade, object-oriented implementation of the **Dynamic Recurrent Functional Link Neural Network (DRFLNN)** for the identification of unknown dynamics in nonlinear systems, as established in the research paper:

> **"A novel dynamic recurrent functional link neural network-based identification of nonlinear systems using Lyapunov stability analysis"** > *Rajesh Kumar & Smriti Srivastava — Neural Computing and Applications (Volume 33, 2021)*

---

## Architectural Overview

The DRFLNN improves upon the conventional Functional Link Neural Network (FLNN) by equipping it with memory features to handle complex nonlinear boundaries over time.

### Key Modifications from Standard FLNN:
1. **Hermite Polynomial Functional Expansion:** Original external input signals are mapped into a higher dimensional space to substitute for hidden layers.
2. **Adjustable Self-Feedback Loop:** A delayed recurrence node output `y(k-1)` multiplied by a learned diagonal weight introduces local internal recurrence.
3. **Linear Feed-Through:** A parallel track connecting the raw unexpanded input vector directly to the summation node via adjustable weights.
4. **Dynamic Back-Propagation (DBP):** Gradient-based updating specifically accounting for tracking delays. 

---

## How to Execute

### 1. Install Dependencies
Ensure you have Python installed, then set up your environment by installing the required numerical and plotting libraries:
```bash
pip install -r requirements.txt

# To run
python train.py