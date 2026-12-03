# Multi-Horizon Retail Demand Forecasting with Tweedie Loss & Conformal Prediction Intervals

An advanced retail demand forecasting project using the Walmart M5 dataset. The project combines statistical forecasting, LightGBM, Tweedie regression, quantile regression, and conformal prediction to generate demand forecasts and estimate prediction uncertainty across multiple forecasting horizons.

## 1. Project Overview

Retail demand forecasting is essential for inventory management, replenishment planning, and supply-chain optimization.

However, retail sales data presents several challenges:

- High percentage of zero-sales observations.
- Intermittent and irregular demand.
- Weekly and yearly seasonality.
- Product and store-level demand variations.
- Price changes, promotions, and calendar events.
- Uncertainty in future demand predictions.

This project develops a multi-horizon forecasting framework to address these challenges and evaluate forecasting accuracy alongside prediction interval reliability.

## 2. Project Objectives

- Analyze large-scale retail sales data.
- Develop leak-free temporal and price-related features.
- Forecast demand across 1-day, 7-day, and 28-day horizons.
- Benchmark statistical and machine learning models.
- Implement Tweedie loss for zero-inflated and skewed demand.
- Use quantile regression to generate prediction bounds.
- Apply conformal prediction to construct prediction intervals.
- Evaluate models using rolling-origin backtesting.
- Analyze forecasting performance across retail hierarchy levels.

## 3. Dataset

**Dataset:** Walmart M5 Retail Sales Forecasting Dataset

**Source:** https://www.kaggle.com/competitions/m5-forecasting-accuracy/data

The dataset contains historical Walmart product sales, calendar information, and selling prices.

### Dataset Files

| File | Description |
|---|---|
| `sales_train_validation.csv` | Historical product sales |
| `sales_train_evaluation.csv` | Extended historical sales |
| `calendar.csv` | Dates, events, and SNAP information |
| `sell_prices.csv` | Product prices across stores |
| `sample_submission.csv` | Submission format |

### Dataset Statistics

| Description | Value |
|---|---:|
| Unique products | 3,049 |
| Stores | 10 |
| Departments | 7 |
| Categories | 3 |
| Product-store series | 30,490 |
| Historical sales observations | 58,327,370 |
| Calendar records | 1,969 |

### Data Quality

- Missing sales observations: 0
- Zero-sales observations: 39,777,094
- Zero-sales percentage: 68.20%
- Non-zero sales percentage: 31.80%
- Missing price observations: approximately 19.37%

The high proportion of zero-sales observations makes intermittent demand an important part of this forecasting problem.

## 4. Technology Stack

| Technology | Purpose |
|---|---|
| Python | Core implementation |
| Pandas | Data manipulation |
| NumPy | Numerical computation |
| Polars | Large-scale data processing |
| LightGBM | Gradient boosting |
| Scikit-learn | Model evaluation |
| Matplotlib | Data visualization |
| Jupyter Notebook | Experimentation |
| Git & GitHub | Version control |

## 5. Data Processing and Feature Engineering

The original wide-format sales dataset is transformed into a structured time-series panel.

The panel contains:

- Product ID
- Store ID
- Date
- Daily sales
- Selling price
- Calendar events
- SNAP indicators

### Temporal Features

- Lag features: 28, 35, 42, and 364 days.
- Rolling mean over 7 and 28 days.
- Rolling standard deviation over 7 and 28 days.
- Exponential moving averages.
- Zero-sales run-length counters.
- Calendar and cyclical date encodings.

### Price and Retail Features

- Price momentum.
- Discount ratio.
- Selling price variations.
- Calendar event indicators.
- SNAP-related features.

Feature engineering uses historical information to avoid future data leakage during model training and validation.

## 6. Forecasting Models

Five forecasting approaches are evaluated.

### 6.1 Seasonal Naive

Uses historical seasonal demand as a baseline for future sales predictions.

### 6.2 Croston SBA

An intermittent demand forecasting method that separately estimates non-zero demand size and the intervals between non-zero sales.

### 6.3 LightGBM L2 Regression

Uses gradient boosting with L2 regression loss to learn demand patterns from engineered temporal, calendar, and price features.

### 6.4 LightGBM Tweedie Regression

Uses Tweedie loss to model non-negative, skewed demand containing a large number of zero observations.

The implemented Tweedie model uses a variance power of **1.2**.

### 6.5 LightGBM Poisson Regression

Uses Poisson loss to model non-negative count-based demand and evaluate its performance against the other forecasting approaches.

## 7. Multi-Horizon Forecasting

The framework evaluates forecasts over multiple prediction horizons:

| Horizon | Forecast Period |
|---|---|
| 1-day | Next day |
| 7-day | Next 7 days |
| 28-day | Next 28 days |

Evaluating multiple horizons helps understand how forecast accuracy changes as the prediction period increases.

## 8. Rolling-Origin Backtesting

A three-fold rolling-origin validation strategy is implemented.

**Forecast horizon: 28 days**

| Fold | Validation Start | Validation End |
|---|---|---|
| Fold 1 | 2016-02-01 | 2016-02-28 |
| Fold 2 | 2016-02-29 | 2016-03-27 |
| Fold 3 | 2016-03-28 | 2016-04-24 |

Each fold trains using historical observations and validates against the subsequent 28-day period.

This provides a chronological evaluation that better represents real-world forecasting conditions.

## 9. Evaluation Metrics

| Metric | Purpose |
|---|---|
| MAE | Measures average absolute prediction error |
| RMSE | Penalizes larger prediction errors |
| WAPE | Measures total absolute error relative to actual demand |
| WRMSSE | Evaluates scaled forecasting error across hierarchical series |
| Pinball Loss | Evaluates quantile forecast accuracy |
| Prediction Interval Coverage | Measures how often actual demand falls inside prediction intervals |
| Mean Interval Width | Measures prediction interval size |

These metrics evaluate both forecasting accuracy and uncertainty estimation.

## 10. Model Performance

### Pooled Forecasting Results

The Tweedie model achieved the following pooled evaluation results:

| Metric | Tweedie Model |
|---|---:|
| MAE | 1.0513 |
| RMSE | 2.2418 |
| WAPE | 76.1595% |

### Hierarchical Evaluation

The Poisson model achieved a custom equal-weighted 12-level WRMSSE of:

**0.728407**

This provides an additional evaluation of forecasting performance across the retail hierarchy.

### Baseline Comparison

Initial Fold 1 baseline results:

| Model | MAE | RMSE | WAPE |
|---|---:|---:|---:|
| Seasonal Naive | 1.1994 | 2.7746 | 87.0989% |
| Croston SBA | 1.0953 | 2.4052 | 79.5378% |

The Tweedie pooled results and the initial baseline Fold 1 results represent different evaluation summaries and should not be treated as a direct same-split comparison.

## 11. Quantile Regression and Pinball Loss

Quantile regression estimates conditional demand quantiles rather than only predicting a single expected value.

The project uses:

- 0.05 quantile for the lower prediction bound.
- 0.95 quantile for the upper prediction bound.

### Pinball Loss Results

| Quantile | Pinball Loss |
|---|---:|
| 0.05 | 0.06877 |
| 0.95 | 0.21168 |

Pinball Loss evaluates how accurately the model predicts a particular quantile. Lower values indicate better quantile forecasting performance.

## 12. Conformal Prediction Intervals

Conformal prediction is used to construct uncertainty intervals around demand forecasts.

The quantile forecasts provide lower and upper prediction bounds. Conformal adjustments are used to improve interval coverage based on calibration residuals.

### Pilot Evaluation – CA_1, Fold 3

| Metric | Result |
|---|---:|
| Prediction Interval Coverage | 94.50% |
| Minimum Horizon Coverage | 93.44% |
| Maximum Horizon Coverage | 95.47% |
| Mean Interval Width | 4.383249 |

The observed 94.50% coverage indicates that approximately 94.5% of actual observations fell within the evaluated prediction intervals.

**Note:** These are pilot results for CA_1, Fold 3, not pooled coverage results across all stores and folds.

## 13. Project Outputs

The project produces outputs for:

- Model predictions.
- Forecasting model comparisons.
- MAE, RMSE, and WAPE evaluation.
- Hierarchical WRMSSE evaluation.
- Quantile predictions.
- Pinball Loss comparisons.
- Prediction interval coverage.
- Conformal interval width.
- Forecast visualizations.
- Data leakage and feature validation checks.

## 14. Installation and Setup

### Prerequisites

- Python 3.13 or compatible Python environment.
- Jupyter Notebook.
- Git.

### Step 1: Clone the Repository

```bash
# Clone the Project 1.2 repository
git clone YOUR_REPOSITORY_URL
```

### Step 2: Navigate to the Project

```bash
# Navigate to the project directory
cd Retail-Demand
```

### Step 3: Create a Virtual Environment

```bash
# Create an isolated Python environment
python -m venv .venv
```

### Step 4: Activate the Environment

```powershell
# Activate the virtual environment on Windows
.venv\Scripts\activate
```

### Step 5: Install Dependencies

```bash
# Install the main project dependencies
pip install numpy pandas polars lightgbm scikit-learn matplotlib jupyter
```

### Step 6: Download the Dataset

Download the M5 dataset from Kaggle and place the required CSV files in the project's data directory.

### Step 7: Launch Jupyter Notebook

```bash
# Start Jupyter Notebook
jupyter notebook
```

Run the notebooks in the order specified in the repository.

## 15. Future Improvements

- Extend conformal interval evaluation across all stores and folds.
- Improve interval calibration across different forecasting horizons.
- Further optimize Tweedie and quantile model parameters.
- Improve hierarchical forecast consistency.
- Explore inventory optimization using predicted demand.
- Develop an interactive retail demand forecasting dashboard.

## 16. Author

**Naghul Pranav**

Computer Science Engineering

GitHub: https://github.com/naghulpranav001

---

**Project Status:** Advanced implementation and evaluation.

This project combines multi-horizon retail demand forecasting, Tweedie regression, hierarchical evaluation, quantile forecasting, and conformal prediction intervals to improve both forecast accuracy and uncertainty estimation.