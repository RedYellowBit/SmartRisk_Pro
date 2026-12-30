# SmartRisk Pro

A local FastAPI dashboard for exploring credit models on synthetic loans. It computes expected loss from probability of default, loss given default and exposure at default. The stress and capital calculations are educational models. They have no regulatory certification.

## Run the loan demo

From the repository root with Python 3.10 in a virtual environment:

```sh
python -m pip install -r requirements.txt
python -m unittest
python -m uvicorn main:app --host 127.0.0.1 --port 8000
```

Open [the dashboard](http://127.0.0.1:8000/) or [the API docs](http://127.0.0.1:8000/docs). Start with POST /api/initialize, then POST /api/train and POST /api/calculate-risk. The application creates smartrisk.db and a local model_registry directory relative to the working directory. Load only artifacts you trust. The test suite includes a fresh SQLite schema check and a check that calibration folds fit their own scalers.

## Reproducing the independent credit benchmark

I. Yeh (2009), [Default of Credit Card Clients](https://doi.org/10.24432/C55S3H), UCI Machine Learning Repository, [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). [Download the original archive](https://archive.ics.uci.edu/static/public/350/default+of+credit+card+clients.zip) outside this checkout. The benchmark verifies its checksum and selects 19 credit limit, repayment history, bill and payment features. It excludes customer ID, demographic columns and future default from inputs.

```mermaid
flowchart TD
  UCI[Credit dataset] --> Split[Stratified split with seed 42]
  Split --> Train[Training rows]
  Train --> Prior[Class prior]
  Train --> LR[Scaled logistic regression]
  Train --> CV[Three-fold isotonic calibration]
  Split --> Hold[Held-out rows]
  Prior --> Metrics[Held-out metrics]
  LR --> Metrics
  CV --> Metrics
  Hold --> Metrics
  Metrics --> Compare[Paired Brier comparison]
  Metrics --> Reliance[Permutation reliance]
```

The benchmark runs separately from the loan interface. Permutation scores describe predictive reliance on this sample and cannot establish causality. Run `python -m unittest test_benchmark`.

Use Python 3.10 in a fresh environment. Run `python -m pip install -r requirements.txt`, `python -m unittest`, then `python benchmark_credit.py /path/to/uci350.zip`. The independent benchmark does not write to the application registry. The loan API still uses its original five-feature contract. UCI lacks equivalent income and loan fields. Never present these figures as API accuracy.

| Model | Accuracy at 0.5 | ROC AUC | Brier | ECE, 10 equal-width bins |
| --- | ---: | ---: | ---: | ---: |
| Training prevalence | 0.7788 | 0.5000 | 0.1723 | 0.00004 |
| Logistic | 0.8092 | 0.7063 | 0.1471 | 0.0431 |
| Isotonic ensemble | 0.8145 | 0.7128 | 0.1428 | 0.0113 |

At the 0.5 threshold the calibrated model caught only **34.97% of defaults**. Average precision was 0.4872. The difference in Brier loss (calibrated minus logistic) was -0.00434, with a 95% paired bootstrap interval of [-0.00560, -0.00302]. The 1,000 resamples reuse held-out rows with both models fixed. They exclude training and cohort uncertainty.

To check what drives predictions, the script shuffles each group of columns together across held-out clients ten times with seed 42. Repayment status had the largest mean increase in Brier loss (+0.05503), followed by payment amounts (+0.00166), bills (+0.00037) and credit limit (-0.00014). Shuffling can break correlations between groups. These are model-level diagnostics, not causal explanations for individual decisions.

The constant predictor's low calibration error reflects similar class prevalence after stratification. It cannot rank clients. The fixed benchmark reproduced the same figures twice. This single historical cohort cannot establish future performance, fairness or regulatory suitability. The application now also fits scaling within calibration and cross-validation folds and can load existing separate scalers. Regression tests cover zero downturn, exposure limits, fold isolation, paired resampling and feature shuffling.
