# AI-Based Multi-Agent UPI Fraud Detection and Prevention System
### Offline PaySim Test Benchmark & Decision-Support Layer

[![Python 3.10+](https://img.shields.io/badge/python-3.10+-blue.svg)](https://www.python.org/downloads/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.0+-ee4c2c.svg)](https://pytorch.org/)
[![XGBoost](https://img.shields.io/badge/XGBoost-2.0+-orange.svg)](https://xgboost.readthedocs.io/)
[![Streamlit](https://img.shields.io/badge/Streamlit-1.28+-ff4b4b.svg)](https://streamlit.io/)
[![Plotly](https://img.shields.io/badge/Plotly-6.0+-00f2fe.svg)](https://plotly.com/)
[![Tests](https://img.shields.io/badge/tests-104%20passed-brightgreen.svg)]()
[![Evaluation](https://img.shields.io/badge/Evaluation-Offline%20PaySim%20Benchmark-informational.svg)]()
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

---

> [!IMPORTANT]
> **Operational Scope & Academic Disclaimer:**
> This system is an **offline evaluation benchmark and decision-support layer** developed and evaluated on the public **PaySim synthetic financial dataset (quarantined test partition: Steps 632–743)**.
> It is **NOT** a live production payment switch or real-time UPI transaction monitoring service. It provides deterministic decision recommendations (`NORMAL`, `REVIEW`, `BLOCK`) and explainable reason codes for evaluation, research, and technical demonstrations.

---

## 1. Project Overview & Objectives

The **AI-Based Multi-Agent UPI Fraud Detection and Prevention System** addresses the fundamental limitations of monolithic, single-model fraud detection architectures in instant payment networks. Modern financial payment fraud spans multiple orthogonal dimensions:
- Extreme transaction velocities and sudden balance-draining transfers.
- Behavioral divergence from historical payment sequences.
- Device fingerprint mismatches and abnormal payment hours.
- Mule account networks and cyclic money-laundering graph clusters.

A single model (such as a solitary XGBoost tree or neural network) struggles to optimize across all these disparate data representations simultaneously.

### Core Project Objectives:
1. **Multi-Agent Decomposition (Level-0 Stacking):** Isolate specialized fraud dimensions into four independent domain models:
   - **Transaction Agent (XGBoost):** Immediate payment and balance discrepancy patterns.
   - **Behaviour Agent (GRU):** Sequential payment history and velocity bursts.
   - **Device & Context Agent (Hybrid 70:30 XGBoost + Isolation Forest):** Environmental and session-level anomaly scoring.
   - **Network Agent (GraphSAGE):** Relational bipartite graph topology and mule network clustering.
2. **Meta-Learning Fusion (Level-1 Stacking):** Combine the 4 bounded agent risk scores using a regularized **Logistic Regression Meta-Learner** ($L_2, C=0.1$, `class_weight="balanced"`).
3. **Probability Calibration:** Apply **Platt Sigmoid Calibration** to map distorted meta-learner scores back to the true empirical base rate, preserving 100% of ranking performance while dropping calibration error by $94.2\%$.
4. **Deterministic Decision Engine:** Enforce a **Tri-State Policy (`NORMAL`, `REVIEW`, `BLOCK`)** with empirical thresholds ($\tau_{\text{review}} = 0.0900$, $\tau_{\text{block}} = 0.1520$) and deterministic attribution reason codes.
5. **Zero Data Leakage:** Ensure strict temporal partition isolation between the model training fold (steps 522–580), held-out validation fold (steps 581–631), and the final untouched test partition (steps 632–743).
6. **Executive Interactive Platform:** Provide a dark cybersecurity/fintech-styled **Streamlit dashboard** for offline transaction auditing, risk gauge visualization, and cryptographic model integrity verification.

---

## 2. System Architecture & Complete Workflow

The system operates across a **7-Stage Pipeline**, intercepting transaction features, orchestrating parallel agent scoring, fusing risk signals, calibrating posterior probabilities, and outputting operational decisions:

```mermaid
flowchart TD
    subgraph S1["Stage 1–4: Level-0 Specialized Agent Scoring"]
        TX_IN["Transaction Payload<br/>(Payer, Payee, Amount, Step, Context)"]

        A1["1. Transaction Agent<br/>(XGBoost on PaySim)"]
        A2["2. Behaviour Agent<br/>(GRU Sequence Model)"]
        A3["3. Device & Context Agent<br/>(Hybrid 70:30 XGB + iForest)"]
        A4["4. Network Agent<br/>(GraphSAGE on Bipartite Graph)"]

        TX_IN --> A1
        TX_IN --> A2
        TX_IN --> A3
        TX_IN --> A4
    end

    subgraph S2["Stage 5: Fusion Meta-Learner"]
        FUS["5. Fusion Meta-Learner<br/>(Logistic Regression, C=0.1, Balanced Weights)<br/>z = w^T s + b<br/>Output: fusion_risk (0.0 to 1.0)"]
        A1 -->|transaction_risk| FUS
        A2 -->|behaviour_risk| FUS
        A3 -->|device_risk| FUS
        A4 -->|network_risk| FUS
    end

    subgraph S3["Stage 6: Probability Calibration"]
        CAL["6. Platt Calibrator<br/>(Sigmoid Scaling over Logit)<br/>P = σ(A · logit(s) + B)<br/>Output: calibrated_probability (0.0 to 1.0)"]
        FUS -->|fusion_risk| CAL
    end

    subgraph S4["Stage 7: Tri-State Decision Engine"]
        DEC["7. Decision Engine<br/>Thresholds: Review = 0.0900 | Block = 0.1520<br/>+ Deterministic Reason Code Attribution"]
        CAL -->|calibrated_probability| DEC

        N["NORMAL<br/>p < 0.0900<br/>(Instant Auto-Approval)"]
        R["REVIEW<br/>0.0900 ≤ p < 0.1520<br/>(Step-Up 2FA / OTP Challenge)"]
        B["BLOCK<br/>p ≥ 0.1520<br/>(Immediate Auto-Decline)"]

        DEC --> N
        DEC --> R
        DEC --> B
    end
```

---

## 3. Specialized Models & Pipeline Components

### 3.1 Transaction Agent
- **Architecture:** Gradient Boosted Decision Trees (`XGBoostClassifier`)
- **Artifact Path:** `models/transaction/transaction_xgboost.joblib`
- **Primary Features:** Raw and log-transformed amounts, payment types (`TRANSFER`, `CASH_OUT`), cyclic temporal encodings (hour-of-day sine/cosine), and balance discrepancy metrics (`orig_balance_diff`, `dest_balance_diff`).
- **Role:** Detects immediate payment-level and balance-draining anomalies.
- **Verified Final Test Metrics (Steps 632–743):**
  - **PR-AUC:** `0.407873`
  - **ROC-AUC:** `0.925167`
  - **Precision:** `66.00%` (0.660031)
  - **Recall:** `34.42%` (0.344249)
  - **F1 Score:** `0.452493`

### 3.2 Behaviour Agent
- **Architecture:** Gated Recurrent Unit (`GRU`) Recurrent Neural Network
- **Artifact Path:** `models/behaviour/behaviour_gru.pt`
- **Primary Features:** Rolling sequential user transaction histories (sequence length = 5, 11 features per step: amount, log-amount, time step delta, transaction counts in prior 1h/24h, rolling mean amount, standard deviation, and z-score).
- **Role:** Detects abrupt velocity bursts and behavioral deviations from an individual user's baseline.
- **Standalone Benchmark Metrics (BankSim Sequential Test):**
  - **PR-AUC:** `0.319788`
  - **ROC-AUC:** `0.898726`
  - **Precision:** `5.75%` (0.057454)
  - **Recall:** `76.65%` (0.766450)
  - **F1 Score:** `0.357695`

### 3.3 Device & Context Agent
- **Architecture:** Hybrid Ensemble: Supervised `XGBoost` ($70\%$) + Unsupervised `Isolation Forest` ($30\%$)
- **Artifact Path:** `models/device/device_context_agent.joblib`
- **Primary Features:** 59 contextual features including client environment, device/session indicators, circadian hour markers, and platform identity proxies.
- **Ensemble Formula:**
  $$\text{device\_risk} = 0.70 \times \text{Risk}_{\text{XGBoost}} + 0.30 \times \text{AnomalyProbability}_{\text{iForest}}$$
- **Role:** Identifies unfamiliar hardware telemetry, off-hours access, and session context shifts.
- **Standalone Benchmark Metrics (IEEE-CIS Contextual Test):**
  - **PR-AUC:** `0.181156`
  - **ROC-AUC:** `0.760545`
  - **Precision:** `25.38%` (0.253765)
  - **Recall:** `21.86%` (0.218618)
  - **F1 Score:** `0.234884`

### 3.4 Network Agent
- **Architecture:** Temporal Graph Neural Network (`GraphSAGE`) with Preprocessing Scaler
- **Artifact Paths:** `models/network/network_graphsage_agent.pt`, `models/network/network_feature_scaler.joblib`
- **Primary Features:** Dynamic bipartite transaction graphs ($Originator \rightarrow Destination$) with temporal snapshot slicing (`HISTORY_WINDOW = 24`, `STEP_STRIDE = 72`), in/out-degree centrality, and neighbor aggregation.
- **Role:** Uncovers mule account rings, fan-in/fan-out laundering, and cyclic transaction clusters.
- **Verified Final Test Metrics (Steps 632–743):**
  - **PR-AUC:** `0.036486`
  - **ROC-AUC:** `0.791691`

### 3.5 Fusion Meta-Learner
- **Architecture:** Regularized Logistic Regression Meta-Learner
- **Artifact Path:** `models/fusion/fusion_model.joblib`
- **Hyperparameters:** `C=0.1` ($L_2$ Ridge penalty), `solver="lbfgs"`, `class_weight="balanced"`, `max_iter=1000`.
- **Learned Formula:**
  $$z = -9.3907 + 14.3944 \cdot s_{\text{tx}} + 0.4547 \cdot s_{\text{beh}} + 0.1562 \cdot s_{\text{dev}} - 2.7577 \cdot s_{\text{net}}$$
  $$\text{fusion\_risk} = \sigma(z) = \frac{1}{1 + e^{-z}}$$
- **Role:** Combines Level-0 risk scores into a unified ranking logit. Raw PaySim attributes are strictly forbidden to prevent meta-level data leakage.

### 3.6 Platt Calibrator
- **Architecture:** Univariate Logistic Sigmoid Scaling over score log-odds
- **Artifact Paths:** `models/fusion/fusion_calibrator_platt.joblib`, `models/fusion/calibrated_fusion_model.joblib`
- **Learned Parameters:** $\text{Slope } A = +1.322447$, $\text{Intercept } B = -5.493828$
- **Calibration Formula:**
  $$z_{\text{cal}} = 1.322447 \cdot \ln\left(\frac{s}{1 - s}\right) - 5.493828$$
  $$\text{calibrated\_probability} = \sigma(z_{\text{cal}}) = \frac{1}{1 + e^{-z_{\text{cal}}}}$$
- **Role:** Re-aligns inflated scores back to the true empirical base rate ($\approx 0.5\% - 1.4\%$), cutting Brier score by $94.2\%$ and ECE by $99.0\%$ while preserving $100\%$ of PR-AUC and ROC-AUC.

### 3.7 Decision Engine
- **Architecture:** Deterministic Tri-State Rule Engine with Attributive Explainability
- **Configuration Path:** `models/decision/decision_config.json`
- **Decision Thresholds:**
  - **`NORMAL`:** $p < 0.0900$ (Instant Auto-Approval for seamless low-risk payments)
  - **`REVIEW`:** $0.0900 \le p < 0.1520$ (Adaptive step-up challenge: dynamic SMS OTP / 2FA)
  - **`BLOCK`:** $p \ge 0.1520$ (Immediate auto-decline of high-confidence fraud attempts)
- **Role:** Maps calibrated posterior probabilities into concrete banking actions and emits primary reason codes (e.g., `HIGH_TRANSACTION_RISK`, `HIGH_BEHAVIOUR_RISK`) based on the highest contributing Level-0 signal.

---

## 4. Redesigned Streamlit Dashboard Overview

The repository features an executive dark cybersecurity/fintech-style dashboard implemented in `streamlit_app/app.py`:

```powershell
# Run the dashboard locally
streamlit run redesigned_dashboard/app.py
```
*Access in browser at:* `http://localhost:8501`

### Key UI Capabilities & Modules:
1. **Header Banner & Stepper:**
   - Visual 7-step process stepper illustrating data flow from Transaction Agent to Decision Engine.
   - Distinct labels confirming the session as an **Offline PaySim Test Evaluation (Steps 632–743)**.
2. **Tab 1 — Executive & Analytics Overview:**
   - 6 KPI glassmorphism cards: Total Evaluated ($89,466$), Fraud Cases ($1,252$), System Recall ($47.12\%$), Precision ($28.63\%$), PR-AUC ($0.3976$), and False Positive Rate ($1.67\%$).
   - Interactive Plotly Donut Chart showing traffic distribution across `NORMAL` ($97.70\%$), `REVIEW` ($0.86\%$), and `BLOCK` ($1.44\%$).
   - State-wise fraud capture and precision enrichment analysis.
3. **Tab 2 — Model Performance & Calibration:**
   - Metric cards for PR-AUC ($0.3976$), ROC-AUC ($0.9376$), Brier Score ($0.0117$), and Log Loss ($0.0493$).
   - **Generalization Comparison Table:** Directly compares held-out validation metrics (steps 581–631) against final test results (steps 632–743).
   - Comparative bar chart of mean agent risk scores on genuine vs. fraud transactions.
   - Reliability calibration table verifying empirical fraud rates across probability deciles.
4. **Tab 3 — Decision Engine & Thresholds:**
   - Three policy tier cards: `NORMAL` ($p < 0.0900$, green), `REVIEW` ($0.0900 \le p < 0.1520$, amber), and `BLOCK` ($p \ge 0.1520$, red).
   - Operational confusion matrix ($590$ True Positives, $1,471$ False Positives, $86,743$ True Negatives, $662$ False Negatives).
5. **Tab 4 — Single Transaction Risk Gauge & Transaction Explorer:**
   - **Interactive Plotly Circular Gauge:** Calibrated from $0\%$ to $30\%$, clearly marked with color-coded threshold zones.
   - **Prominent Calibrated Score Display:** Prominently highlights the final calibrated fraud probability in both decimal and percentage: e.g., **`0.1360 (13.60%)`**.
   - **Separate Signal Breakdown:** Displays the 4 Level-0 agent scores ($2 \times 2$ grid) distinct from the uncalibrated `fusion_risk` score.
   - **Attribution Reason Code Banner:** Displays deterministic explanation codes (e.g., `HIGH_BEHAVIOUR_RISK`) and top signal contributors.
   - **Filterable Records Table:** Slices transactions by decision state, ground truth, or account search.
6. **Tab 5 — Governance & Cryptographic Audit:**
   - **Partition Isolation Audit:** Verifies $89,466$ test rows with zero data leakage into training or calibration folds.
   - **Cryptographic Model Checksums:** Displays SHA-256 integrity hashes for model and decision config artifacts.

---

## 5. Verified Evaluation Results

All metrics documented below are extracted directly from authoritative evaluation files ([final_test_metrics.json](file:///c:/Users/DELL/OneDrive/Desktop/Multi-Agent-UPI-Fraud-Detection-Prevention/artifacts/metrics/final_test_metrics.json) and [calibration_metrics.json](file:///c:/Users/DELL/OneDrive/Desktop/Multi-Agent-UPI-Fraud-Detection-Prevention/artifacts/metrics/calibration_metrics.json)):

### 5.1 Test Partition Profile (Steps 632–743)
- **Total Test Transactions:** `89,466`
- **Total Ground-Truth Frauds:** `1,252`
- **Total Ground-Truth Genuine:** `88,214`
- **Empirical Base Rate:** `1.3994%`

### 5.2 Decision Engine Tri-State Allocation
| Decision Tier | Transactions | % of Total | Frauds Captured | Genuine Accounts | State Precision | Operational Policy |
| :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| **`NORMAL`** | 87,405 | 97.70% | 662 (Missed) | 86,743 | 0.76% | Auto-Approved without friction |
| **`REVIEW`** | 770 | 0.86% | 104 | 666 | 13.51% | Step-Up 2FA / OTP Challenge |
| **`BLOCK`** | 1,291 | 1.44% | 486 | 805 | 37.65% | High-confidence Auto-Decline |
| **Total Test Set** | **89,466** | **100.00%** | **1,252** | **88,214** | **1.40%** | **Complete Test Partition** |

### 5.3 System-Level Intervention Metrics (REVIEW + BLOCK)
| Metric | Value | Technical & Operational Significance |
| :--- | :---: | :--- |
| **True Positives (TP)** | **590** | Frauds caught ($104$ in `REVIEW` + $486$ in `BLOCK`) |
| **False Positives (FP)** | **1,471** | Genuine transactions challenged ($666$ in `REVIEW` + $805$ in `BLOCK`) |
| **True Negatives (TN)** | **86,743** | Genuine transactions approved without friction |
| **False Negatives (FN)** | **662** | Frauds missed in the `NORMAL` tier |
| **System Precision** | **28.63%** | $590 / (590 + 1,471)$ — **20.5× enrichment** over the $1.40\%$ base rate |
| **System Recall** | **47.12%** | $590 / 1,252$ — nearly half of all fraud attempts intercepted |
| **System F1 Score** | **0.3562** | Harmonic mean of precision and recall |
| **False Positive Rate (FPR)** | **1.67%** | $1,471 / 88,214$ — minimal customer friction rate |
| **Total Alert Volume** | **2,061** | **2.30%** total operational workload |

### 5.4 Progression from Agents to Calibrated Fusion
| Component | Partition Evaluated | PR-AUC | ROC-AUC | Precision | Recall | F1 Score |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| **Transaction Agent (XGBoost)** | PaySim Final Test (Steps 632–743) | 0.4424 | 0.9383 | — | — | — |
| **Behaviour Agent (GRU)** | PaySim Final Test (Steps 632–743) | 0.0137 | 0.3719 | — | — | — |
| **Device & Context (Hybrid)** | PaySim Final Test (Steps 632–743) | 0.0311 | 0.5582 | — | — | — |
| **Network Agent (GraphSAGE)** | PaySim Final Test (Steps 632–743) | 0.0497 | 0.6386 | — | — | — |
| **Fusion Meta-Learner (Raw)** | PaySim Held-Out Val (Steps 581–631) | 0.4077 | 0.9397 | 30.84% | 50.94% | 0.3842 |
| **Platt Calibrated System** | PaySim Held-Out Val (Steps 581–631) | 0.4077 | 0.9397 | 30.84% | 50.94% | 0.3842 |
| **Full System (Intervention)** | **PaySim Final Test (Steps 632–743)** | **0.3976** | **0.9376** | **28.63%** | **47.12%** | **0.3562** |

*\*Note: The Behaviour Agent and Device Agent were trained and benchmarked standalone on BankSim and IEEE-CIS benchmark datasets respectively. Their feature extractors produce bounded risk signals ($0.0 \le s \le 1.0$) consumed alongside Transaction and Network agent scores by the Fusion Meta-Learner during the unified PaySim evaluation pipeline.*

---

## 6. Strict Partition Architecture & Zero-Leakage Controls

To uphold scientific validity, all components adhere to strict temporal partitioning:

```
PaySim Dataset Chronological Horizon (Steps 1 to 743)
┌──────────────────────────────────────┬──────────────────────┬─────────────────────────┐
│       Agent Training Partition       │   Validation Split   │   Final Test Partition  │
│           (Steps 1 to 520)           │  (Steps 522 to 631)  │   (Steps 632 to 743)    │
│  • Transaction Agent Fitted          │                      │                         │
│  • Behaviour Agent Fitted            ├───────────┬──────────┤  • Strictly Quarantined │
│  • Device Agent Fitted               │ Train Fold│ Val Fold │  • Zero Data Leakage    │
│  • Graph Scaler Fitted (≤ 520)       │ (522–580) │ (581–631)│  • 89,466 Test Rows     │
│                                      │ • Fusion  │ • Locked │  • Evaluated Once       │
│                                      │ • Platt   │   Val Ref│                         │
│                                      │ • Decision│   Metrics│                         │
└──────────────────────────────────────┴───────────┴──────────┴─────────────────────────┘
```

1. **Partition Isolation:** Steps 632–743 were permanently quarantined until all model weights, calibration parameters, and decision thresholds were frozen.
2. **Out-of-Fold Fusion Training:** The Fusion Meta-Learner was fitted exclusively on validation training fold steps `522–580`.
3. **Platt Calibration Fitting:** Platt parameters were fitted strictly on steps `522–580` and validated on steps `581–631`.
4. **Frozen Decision Thresholds:** Decision boundaries ($0.0900$ and $0.1520$) were locked prior to final evaluation.

---

## 7. Project Directory Structure

```text
Multi-Agent-UPI-Fraud-Detection-Prevention/
├── api/                        # FastAPI / inference endpoints (service interface)
├── artifacts/                  # Persisted evaluation artifacts and predictions
│   ├── metrics/                # Authoritative JSON metric summaries
│   │   ├── calibration_metrics.json    # Platt & Isotonic calibration comparisons
│   │   ├── decision_engine_metrics.json# Tri-State threshold evaluation metrics
│   │   ├── final_test_metrics.json     # Final test evaluation metrics
│   │   ├── fusion_metrics.json         # Fusion meta-learner training metrics
│   │   └── network_agent_metrics.json  # GraphSAGE evaluation metrics
│   └── predictions/            # Prediction CSV datasets
│       ├── final_test_predictions.csv  # Complete scored test partition records
│       ├── fusion_val_predictions.csv  # Validation fold predictions
│       └── fusion_validation_aligned.csv # Aligned multi-agent risk matrix
├── configs/                    # System hyperparameters and configuration schemas
├── data/                       # Raw datasets (PaySim, BankSim, IEEE-CIS - gitignored)
├── docs/                       # Architectural notes and technical viva guides
├── models/                     # Serialized production model checkpoints
│   ├── behaviour/              # behaviour_gru.pt (PyTorch GRU checkpoint)
│   ├── decision/               # decision_config.json, decision_engine.joblib
│   ├── device/                 # device_context_agent.joblib (XGB + iForest)
│   ├── fusion/                 # calibrated_fusion_model.joblib, fusion_model.joblib, calibrators
│   ├── network/                # network_graphsage_agent.pt, network_feature_scaler.joblib
│   └── transaction/            # transaction_xgboost.joblib (XGBoost Classifier)
├── scripts/                    # Pipeline execution and training scripts
│   ├── evaluate_final_test.py  # Evaluates frozen system on final test partition
│   ├── run_decision_engine.py  # Evaluates Decision Engine thresholds
│   ├── train_behaviour_agent.py# Trains GRU Behaviour Agent
│   ├── train_calibration.py    # Fits and benchmarks Platt vs. Isotonic calibrators
│   ├── train_device_agent.py   # Trains Hybrid Device & Context Agent
│   ├── train_fusion_model.py   # Trains out-of-fold Fusion Meta-Learner
│   ├── train_network_agent.py  # Trains temporal GraphSAGE Network Agent
│   └── train_transaction_agent.py # Trains XGBoost Transaction Agent
├── src/                        # Core Python package
│   ├── agents/                 # Level-0 Agent implementations
│   ├── data/                   # Data loaders, snapshot iterators, graph builders
│   ├── decision/               # DecisionEngine and DecisionConfig classes
│   ├── evaluation/             # Metrics calculators, ECE, Brier score routines
│   ├── explainability/         # Deterministic reason-code attribution mapping
│   ├── features/               # Specialized feature engineering transformers
│   ├── fusion/                 # FusionMetaLearner, PlattCalibrator, CalibratedFusionModel
│   └── utils/                  # Logging, cryptographic hashing, and artifact I/O
├── streamlit_app/              # Streamlit interactive evaluation dashboard
│   └── app.py                  # Main Streamlit dashboard script
├── tests/                      # Automated pytest suite (104 passed tests)
├── .gitignore                  # Git exclusion rules for large datasets and binaries
├── requirements.txt            # Core production dependencies
├── requirements-dev.txt        # Development, testing, and linting dependencies
└── README.md                   # Comprehensive project documentation
```

---

## 8. How to Run

### Prerequisites
- **Operating System:** Windows 10/11, macOS, or Linux
- **Python Version:** Python `3.10` to `3.12` recommended
- **Git** installed

### 1. Clone the Repository
```powershell
git clone https://github.com/vinaykumar960/upi-fraud-detection-prevention.git
cd upi-fraud-detection-prevention
```

### 2. Set Up a Virtual Environment
```powershell
# Windows (PowerShell)
python -m venv venv
.\venv\Scripts\Activate.ps1

# Linux / macOS
python3 -m venv venv
source venv/bin/activate
```

### 3. Install Dependencies
```powershell
pip install --upgrade pip
pip install -r requirements.txt
pip install plotly
```

### 4. Launch the Interactive Dashboard
The repository includes all precomputed evaluation artifacts and predictions. **You do not need to retrain models to view the complete system**:
```powershell
streamlit run redesigned_dashboard/app.py
```
Open your web browser at: **`http://localhost:8501`**

### 5. Run Automated Tests
Execute the comprehensive automated test suite (verifying agent logic, bounds, calibration, and decision policies):
```powershell
python -m pytest tests/
```
*Expected output:* **`104 passed`**

### 6. (Optional) Run Pipeline Evaluation Scripts
To re-evaluate the frozen models on existing predictions without retraining:
```powershell
# Evaluate decision engine thresholds on validation folds
python scripts/run_decision_engine.py

# Re-run full final test evaluation audit (Steps 632–743)
python scripts/evaluate_final_test.py
```

---

## 9. Technology Stack

- **Core Language:** Python 3.10+
- **Machine Learning & Ensembling:** Scikit-learn, XGBoost, Isolation Forest
- **Deep Learning & Sequence Modeling:** PyTorch, GRU (Gated Recurrent Unit)
- **Graph Neural Networks:** PyTorch Geometric (PyG), GraphSAGE
- **Data Engineering:** Pandas, NumPy, SciPy
- **Interactive UI & Visualization:** Streamlit, Plotly Graph Objects
- **Automated Testing & Quality:** Pytest (104 tests)
- **Serialization & Checkpoints:** Joblib, PyTorch TorchScript/StateDict

---

## 10. Engineering Contributions

1. **Orthogonal Multi-Agent Decomposition:** Separates transaction tabular features, sequence burst histories, device anomalies, and graph topology into independent specialist models.
2. **Leakage-Free Out-of-Fold Fusion:** Trains Level-1 meta-learners strictly on chronological validation predictions rather than in-sample training data.
3. **Continuous Probability Calibration:** Demonstrates the necessity of Platt scaling to adjust for class-balanced training, achieving a $94.2\%$ drop in calibration error without rank degradation.
4. **Tri-State Operational Policy:** Replaces naive binary cutoffs with an operational architecture (`NORMAL`, `REVIEW`, `BLOCK`) featuring adaptive step-up authentication.
5. **Deterministic Regulatory Explainability:** Emits instantaneous, human-readable attribution reason codes derived from leading agent signals in sub-microsecond latency.
6. **Strict Verification Standards:** Quarantined final test data (steps 632–743) evaluated only after permanent model and threshold lock.

---

## 11. Known Limitations

In the interest of scientific integrity, the following academic limitations are acknowledged:
1. **Benchmark Datasets vs. Proprietary Bank Logs:** Evaluated on public benchmark datasets (PaySim, BankSim, IEEE-CIS) rather than real proprietary UPI core banking network feeds.
2. **Synthetically Aligned Telemetry:** PaySim lacks native hardware telemetry; device risk is modeled using IEEE-CIS contextual distributions projected onto PaySim accounts.
3. **Graph Sparsity in Hourly Slices:** Temporal GraphSAGE exhibits lower standalone PR-AUC ($0.0365$) in the test set due to entity sparsity across hourly graph snapshots, while retaining strong ROC-AUC ($0.7917$).
4. **Analytical Decision Layer:** The system outputs classification states; physical delivery of SMS OTPs or automated bank account freezes requires integration with external banking gateway hosts.

---

## 12. License & Academic Disclaimer

### Academic Project Disclaimer
> This software is an academic engineering project developed for research and demonstration purposes in multi-agent artificial intelligence and payment fraud prevention. It is evaluated on public research benchmark datasets and is **not an officially certified banking payment switch**. It should not be deployed in live financial production environments without independent regulatory certification, security audits, and integration with authorized core banking protocols.

### License
This project is licensed under the **MIT License** — see the [LICENSE](LICENSE) file for details.
