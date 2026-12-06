# Bayesian A/B Testing & Multi-Armed Bandit Engine

A probabilistic experimentation and reinforcement learning simulator built with **Python**, **SciPy**, **Matplotlib**, and **Streamlit** comparing **Beta-Binomial Bayesian Inference** (posterior probability & Expected Loss) against **Thompson Sampling** dynamic traffic allocation.

🚀 **Live Demo:** [Try the Bayesian & Bandit Simulator Here](https://oscar-bayesian-bandit.streamlit.app/)

## System Architecture
```mermaid
flowchart LR
    A[Observed Conversion Data<br/>Control vs. Variants] --> B[Beta-Binomial Conjugate Model<br/>100k Monte Carlo Draws]
    B --> C[Decision Risk Engine<br/>P(B > A) & Expected Loss]
    A --> D[Thompson Sampling Bandit<br/>Dynamic Traffic Allocation]
    C --> E[Streamlit Web App<br/>Posteriors & Regret Curves]
    D --> E
```

## Project Structure
* `src/bayesian_bandit.py` — Computes conjugate Beta-Binomial posterior distributions, Monte Carlo win probabilities, expected deployment loss, 95% credible intervals, and simulates Thompson Sampling vs. uniform A/B/n traffic allocation.
* `app.py` — Interactive Streamlit application with posterior density visualizations, risk-threshold deployment recommendations, and multi-arm regret tracking.
* `requirements.txt` — Project dependencies.

## Key Technical Highlights
* **Risk-Quantified Decision Making:** Replaces rigid p-value cutoffs with **Expected Loss** (expected conversion drop if choosing an inferior variant), enabling business-aligned stopping rules.
* **Exploration vs. Exploitation:** Demonstrates how **Thompson Sampling** shifts visitor traffic dynamically toward top-performing variants in real time, cutting cumulative opportunity regret compared to static splits.
* **Vectorized Monte Carlo Simulation:** Runs 100,000 posterior draws per evaluation in milliseconds using NumPy's `Generator` API.

<img width="916" height="374" alt="image" src="https://github.com/user-attachments/assets/ef53ce28-d9af-4d60-ba59-be550809213e" />

