# Nasdaq-100 Vectorized Backtesting Simulation System

An end-to-end computational and mathematical framework built to simulate, evaluate, and optimize algorithmic trading strategies on a 5-year daily asset universe of the Nasdaq-100 (2021–2026). Developed for INDENG 231.

## 📊 Core Performance & Deliverables

The simulation environment evaluates strategies against two distinct benchmarks: **B1 (Equal-Weighted Buy-and-Hold)** and **B2 (Cap-Weighted Benchmark)**. Both custom implementations outperformed the baselines through systemic risk mitigation and velocity-driven momentum filters.

* **Engine Architecture:** Implemented atomic transaction executions, transaction cost adjustments (bps friction matrix), and cross-sectional rebalancing metrics inside a decoupled matrix engine (`backtest.py`).
* **Strategy A (Trend-Filtered Momentum):** Achieved a **1.161 Sharpe Ratio** by integrating a dual-factor 50/200 SMA regime filter to capture structural trends while mitigating drawdown risk during severe market corrections.
* **Strategy B (Aggressive Focused Momentum):** Achieved a **1.361 Sharpe Ratio** using long skip-adjusted momentum vectors concentrated into the top 5 highest-velocity assets with an inverse-volatility weighting schema.
* **Risk Control Baseline:** Demonstrated a **3× maximum drawdown reduction** over traditional buy-and-hold benchmarks using systemic risk-parity variance allocation.

---

## 🛠️ Repository Layout

* `backtest.py`: The core vectorized backtesting engine, performance metrics calculator, and base strategy abstract structures.
* `project1_backtesting_final.ipynb`: Experimental research notebook containing strategic configurations, asset allocation models, risk-parity calculations, and performance visualizations.
* *Note: The historical dataset (`nasdaq100_daily_5y.csv`) is safely bypassed via `.gitignore` to maintain a high-performance repository footprint and comply with file size restrictions.*

---

## 🚀 Getting Started

### 1. Environment Setup
Ensure you have a local environment running Python 3.9+ or a configured Conda environment:
```bash
pip install numpy pandas matplotlib jupyter
