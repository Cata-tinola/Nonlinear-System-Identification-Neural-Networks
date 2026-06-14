# Modified Elman Neural Network (MENN) for System Identification

This repository contains a clean, modular Python implementation of a **Modified Elman Neural Network (MENN)** built from scratch using NumPy. 

The implementation draws architectural inspiration from nonlinear predictive controller research methodologies, notably tracking dynamic system states via modified recurrent context layers.

> **Reference Context:** *Neural Predictive Controller of Nonlinear Systems Based on Quasi-ARX Neural Network* (Sutrisno, Abu Jami'in, and Hu, 2012).

---

## Architectural Distinctions: ENN vs. MENN

A standard Elman Neural Network (ENN) uses a context layer to store the hidden layer activations from the previous time step ($C(k) = H(k-1)$). 

A **Modified Elman Neural Network (MENN)** introduces internal self-feedback loops within the context nodes themselves. This allows the network to retain a fading memory of *multiple* past states, effectively handling higher-order temporal dynamics.

**The Context Layer Update Equation:**
$$C(k) = \alpha C(k-1) + H(k-1)$$
*(Where $\alpha$ is the self-feedback gain, stabilizing the memory decay).*

---

## Repository Files
* `model.py`: Object-oriented NumPy implementation of the MENN architecture and its Back-Propagation Through Time (BPTT) logic.
* `train.py`: The execution script that generates synthetic auto-regressive nonlinear plant data, trains the MENN, and evaluates its predictive tracking on unseen test data.

## How to Execute

### 1. Install Dependencies
Set up your environment by installing the required numerical computing and plotting libraries:
```bash
pip install -r requirements.txt

# To run
python train.py