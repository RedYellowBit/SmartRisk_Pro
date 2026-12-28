# SmartRisk Pro

> **Enterprise Credit Risk & Capital Management Platform**

Investment banking-grade risk management system with Basel III compliance, credit modeling, and stress testing.

---

## ✨ Features

**Credit Risk Modeling**
- ML-based PD model (Logistic Regression + Calibration)
- Model versioning with performance tracking
- S&P rating scale mapping (AAA to D)

**Risk Analytics**
- Expected Loss (EL): PD × LGD × EAD
- Unexpected Loss (UL): Portfolio volatility with correlation
- Economic Capital (EC): VaR(99.9%) - EL
- Concentration metrics: HHI, diversification score

**Basel III Compliance**
- IRB Foundation & Standardized approaches
- Capital buffers (Conservation, Countercyclical, G-SIB)
- Risk-weighted assets (RWA) computation

**Stress Testing**
- Severe Recession, Moderate Stress, Stagflation scenarios
- Macro parameter shocks (unemployment, GDP, rates, housing)

---

## 🛠️ Tech Stack

**Backend**: FastAPI, SQLAlchemy, SQLite  
**ML**: scikit-learn, NumPy, pandas, SciPy  
**Frontend**: JavaScript, Chart.js  
**Architecture**: Domain-Driven Design

---

## 📦 Installation

```bash
# Clone and setup
git clone <repository-url>
cd smartrisk-pro
python -m venv venv
source venv/bin/activate  # Windows: venv\Scripts\activate
pip install -r requirements.txt

# Run
python main.py
```

Open: `http://localhost:8000`

---

## 🚀 Quick Start

1. Load Portfolio Data (200 sample loans)
2. Build Credit Model (train PD model)
3. Assess Portfolio Risk (calculate EL, UL, EC)
4. Run Stress Test (apply scenarios)
5. Calculate Capital (Basel III requirements)

API Docs: `http://localhost:8000/docs`

---

## 📁 Project Structure

```
smartrisk-pro/
├── domain/                    # Business logic
│   ├── entities.py           # Loan, RiskScore, CapitalPosition
│   ├── value_objects.py      # PD, LGD, EAD, UL
│   └── services/             # Basel III, Stress, Analytics
├── application/              # Use cases & workflows
├── infrastructure/           # Data access layer
├── models/                   # ML models & registry
├── routes/                   # API endpoints
├── frontend/                 # Dashboard UI
├── database.py               # ORM models
└── main.py                   # Entry point
```

---

## 📐 Key Formulas

**Expected Loss**
```
EL = PD × LGD × EAD
```

**Unexpected Loss**
```
UL = EAD × LGD × √(PD × (1 - PD))
```

**Economic Capital**
```
EC = VaR(99.9%) - EL
```

**Basel III RWA**
```
RWA = K × 12.5 × EAD
K = [LGD × N((N⁻¹(PD) + √ρ × N⁻¹(0.999)) / √(1-ρ)) - PD × LGD] × MA
```

---

## ⚙️ Configuration

Create `.env`:
```env
DATABASE_URL=sqlite:///./smartrisk.db
MODEL_REGISTRY_PATH=./model_registry
API_PORT=8000
```

---

## 🧪 Testing

```bash
pip install pytest pytest-cov
pytest --cov=.
```

---

<div align="center">

**Built for Risk Professionals**

</div>

## Reproducing the independent credit benchmark

I. Yeh (2009), [Default of Credit Card Clients](https://doi.org/10.24432/C55S3H), UCI Machine Learning Repository, [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). [Download the original archive](https://archive.ics.uci.edu/static/public/350/default+of+credit+card+clients.zip) outside this checkout. The benchmark verifies its checksum and selects 19 credit limit, repayment history, bill and payment features. It excludes customer ID, demographic columns and future default from inputs.

```mermaid
flowchart LR
  UCI[30000 records] --> Split[Stratified seed 42]
  Split --> Train[24000 train]
  Train --> Prior
  Train --> Logistic[Fold-local standardization and logistic model]
  Logistic --> Calibration[Three-fold isotonic calibration]
  Split --> Test[6000 held out]
  Prior --> Metrics
  Logistic --> Metrics
  Calibration --> Metrics
  Test --> Metrics
```

Use Python 3.10 in a fresh environment. Run `python -m pip install -r requirements.txt`, `python -m unittest`, then `python benchmark_credit.py /path/to/uci350.zip`. The independent benchmark does not write to the application registry. The loan API still uses its original five-feature contract. UCI lacks equivalent income and loan fields. Never present these figures as API accuracy.

| Model | Accuracy at 0.5 | ROC AUC | Brier | ECE, 10 equal-width bins |
| --- | ---: | ---: | ---: | ---: |
| Training prevalence | 0.7788 | 0.5000 | 0.1723 | 0.00004 |
| Logistic | 0.8092 | 0.7063 | 0.1471 | 0.0431 |
| Isotonic ensemble | 0.8145 | 0.7128 | 0.1428 | 0.0113 |

The constant predictor's low calibration error reflects similar class prevalence after stratification. It cannot rank clients. The fixed benchmark reproduced the same figures twice. This single historical cohort cannot establish future performance, fairness or regulatory suitability. The application now also fits scaling within calibration and cross-validation folds and can load existing separate scalers. Six regression tests pass, including previously failing zero downturn, exposure limits and fold isolation checks.
