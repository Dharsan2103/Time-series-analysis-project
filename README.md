# 📈 NVIDIA Stock Price Forecasting — Time Series Analysis

A comprehensive time series analysis and forecasting project on **NVIDIA (NVDA) stock prices**, comparing four classical and deep learning models: **ARIMA**, **SARIMA**, **Prophet**, and **LSTM**.

---

## 📁 Project Structure

```
├── Stock_Market_Analysis_Visualization.ipynb   # EDA and visualization
├── ARIMA_FINAL_CLEANED.ipynb                   # ARIMA model + 180-day forecast
├── SARIMA_FINAL.ipynb                          # SARIMA with grid search (AIC)
├── Prophet_Model_Final.ipynb                   # Facebook Prophet forecast (90 days)
├── LSTM.ipynb                                  # Vanilla LSTM + Bidirectional LSTM
└── timeseries_final.ipynb                      # Consolidated ARIMA pipeline script
```

---

## 📊 Dataset

- **Stock:** NVIDIA Corporation (NVDA)
- **File:** `nvidia_stock_cleaned.csv`
- **Features used:** `date`, `close`, `volume`
- **Frequency:** Daily / Business days

---

## 🔍 Exploratory Data Analysis

Notebook: `Stock_Market_Analysis_Visualization.ipynb`

- NVIDIA closing price trend over time
- Trading volume over time
- Summary statistics and distribution analysis
- Correlation between volume and closing price (scatter plot)
- Box plots for price distribution by year

---

## 🤖 Models

### 1. ARIMA — AutoRegressive Integrated Moving Average
**Notebook:** `ARIMA_FINAL_CLEANED.ipynb` | **Script:** `timeseries_final_code.py`

- Used `auto_arima` (pmdarima) to automatically select the best `(p, d, q)` order
- 80/20 train-test split
- Evaluated on test set with MAE and RMSE
- Final model trained on full data for a **180 business-day future forecast** with 95% confidence intervals

### 2. SARIMA — Seasonal ARIMA
**Notebook:** `SARIMA_FINAL.ipynb`

- Extended ARIMA with seasonal components `(P, D, Q, s)`
- Grid search over seasonal and non-seasonal parameters, best model selected by **AIC**
- ADF test used to verify stationarity
- Weekly seasonality period (`s=7`) explored

### 3. Prophet
**Notebook:** `Prophet_Model_Final.ipynb`

- Facebook Prophet model fit on full historical data
- **90 business-day forecast** generated
- Evaluated using MAE and RMSE on in-sample fitted values
- Trend and seasonality components visualized

### 4. LSTM — Long Short-Term Memory
**Notebook:** `LSTM.ipynb`

- **Vanilla LSTM:** Single-layer LSTM trained on 60-day sliding windows with MinMax scaling
- **Fine-tuned Bidirectional LSTM:** Two stacked Bidirectional LSTM layers (64 units each) with Dropout (0.3) for regularization
- Seasonal decomposition (additive, period=252) for trend analysis
- Recursive **5-year future forecast** generated
- Evaluated with RMSE and MAE

---

## 📦 Requirements

```bash
pip install pandas numpy matplotlib seaborn statsmodels pmdarima scikit-learn prophet keras tensorflow
```

---

## 🚀 How to Run

1. Clone the repository:
   ```bash
   git clone https://github.com/Dharsan2103/Time-series-analysis-project.git
   cd Time-series-analysis-project
   ```

2. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```

3. Open any notebook in **Jupyter** or **Google Colab** and run all cells.

> **Note:** The dataset path in some notebooks points to `/content/nvidia_stock_cleaned.csv` (Google Colab). Update the path to your local file if running locally.

---

## 📌 Key Takeaways

| Model | Strengths | Best For |
|---|---|---|
| ARIMA | Simple, interpretable | Short-term linear trends |
| SARIMA | Handles weekly seasonality | Seasonal patterns |
| Prophet | Handles holidays & trend changes | Medium-term business forecasting |
| LSTM | Captures non-linear patterns | Long-term deep learning forecast |

---

## 👤 Author

**Dharsan G S** — [@Dharsan2103](https://github.com/Dharsan2103)
