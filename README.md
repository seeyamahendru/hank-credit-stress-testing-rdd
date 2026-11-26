# Macro-Credit Stress Testing & RDD Model Risk Simulation

**Author:** [Seeya Mahendru]  
**Tech Stack:** Python, PyTorch, NumPy, Pandas, Statsmodels, Matplotlib  

---

## 1. Executive Summary
Consumer banks routinely assign credit limits using hard credit-score cutoffs (e.g., CIBIL 750 or FICO 680) and evaluate the causal default impact of those policies using **Regression Discontinuity Designs (RDD)**. 

This project builds a **Heterogeneous Agent New Keynesian (HANK)** credit simulation solved via **Deep Learning (PyTorch)** to stress-test a portfolio of 50,000 revolving borrowers under an interest-rate and inflation shock. It demonstrates how liquidity-constrained borrowers cluster near high debt burdens just above credit-limit cliffs—and proves that standard RDD evaluations suffer from severe **attenuation bias (-7.76 pp)** due to general-equilibrium inflation spillovers (SUTVA violations) and strategic score manipulation.

---

## 2. Structural Model & Deep Learning Solver

### Household Optimization Problem
Each borrower $i$ chooses consumption $c_{i,t}$ and next-period revolving credit card balance $b_{i,t+1}$ to maximize expected discounted CRRA utility:

$$\max_{\{c_{i,t}, b_{i,t+1}\}} \mathbb{E}_0 \sum_{t=0}^{\infty} \beta^t \frac{c_{i,t}^{1-\gamma}}{1-\gamma}$$

subject to the revolving debt law of motion and hard credit-limit borrowing constraint:

$$b_{i,t+1} = (1 + r_t) b_{i,t} + c_{i,t} - y_{i,t}, \qquad 0 \le b_{i,t+1} \le L_i$$

where $L_i$ exhibits a sharp discontinuity at the CIBIL 750 threshold (`₹50,000` below vs. `₹2,00,000` above).

### Neural Network Policy Approximation (PyTorch)
Instead of traditional grid-based Value Function Iteration, a 3-layer Multi-Layer Perceptron (`BorrowerPolicyNet`) approximates the continuous policy rule $c_{i,t} = \pi_\theta(b_{i,t}, y_{i,t}, L_i, r_t)$ by directly minimizing **Euler Equation residuals** across stochastic income draws:

$$\mathcal{L}(\theta) = \mathbb{E}\left[ \mathbb{I}(b_{i,t+1} < L_i) \left( u'(c_{i,t}) - \beta(1+r_t)\mathbb{E}_t[u'(c_{i,t+1})] \right)^2 \right]$$

---

## 3. Key Stress-Testing & Econometric Findings


1. **Credit-Limit Debt Overhang:** Crossing the CIBIL 750 threshold unlocks a 4x higher credit limit, causing pre-shock steady-state revolving debt to jump from **₹20,699** (41.4% utilization) to **₹1,35,370** (67.7% utilization) among liquidity-constrained borrowers with identical incomes.
2. **Tail-Risk Default Surge (90+ DPD):** Under an RBI rate hike (APR rising from 42% to 48%) paired with a 10% real disposable income inflation squeeze, 90+ DPD default rates surge from **36.65%** below the cutoff to **49.56%** above the cutoff.
3. **RDD Misspecification & SUTVA Bias:**


| Econometric Metric (Bandwidth = ±15 pts) | Estimated Jump (LATE) | Statistical Significance |
| :--- | :---: | :---: |
| **True Structural Default Jump (No Spillovers)** | **+15.60%** | $p < 0.0001$ |
| **Naive Observed RDD Estimate (With GE & Bunching)** | **+7.85%** | $p < 0.0001$ |
| **RDD Attenuation Bias** | **-7.76 pp** | Underestimates risk by ~50% |

---

## 4. Banking & Model Risk Implications (IFRS 9 / CCAR)
* **Static Micro-Models Underestimate Tail PD:** Evaluating credit-limit policies using benign-regime RDD masks latent debt overhang that only triggers non-linearly during macro downturns.
* **General Equilibrium Spillovers:** Credit-driven demand expansion pushes up aggregate inflation, eroding real income for control-group borrowers below the cutoff and attenuating naive causal risk estimates.

