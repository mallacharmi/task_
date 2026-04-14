# 🌧️ Rainfall Prediction using Transformer Model

## 📌 Project Overview

This project focuses on predicting **rainfall occurrence** using deep learning techniques based on **ERA5 hourly weather data**.

The objective is to predict whether it will **rain or not (classification)** **6 hours ahead**, using historical atmospheric conditions from the past 24 hours.

Initially, regression models were used, but due to the **highly imbalanced nature of rainfall data**, the problem was reformulated as a **classification task**, leading to significantly improved performance.

---

## 📊 Dataset

- **Source:** ERA5 Reanalysis Dataset
- **Location:** Leh
- **Time Range:** 2005 – 2025
- **Resolution:** Hourly data

### Sample Features:

- `t2m` → Temperature
- `d2m` → Dew Point Temperature
- `sp` → Surface Pressure
- `u10`, `v10` → Wind Components
- `tcwv` → Total Column Water Vapour

### Target Variable:

- `tp` → Total Precipitation

---

## 🎯 Problem Statement

Predict whether **rainfall will occur (Rain / No Rain)** **6 hours ahead**, based on **previous 24 hours of weather data**.

---

## ⚙️ Data Preprocessing

The following preprocessing steps were applied:

- Removed missing and invalid values
- Selected relevant meteorological features
- Sorted data chronologically
- Normalized features using MinMaxScaler
- Created time-series sequences (24-hour input window)
- Generated future prediction target (6-hour ahead)
- Split dataset into training (70%) and testing (30%)

---

## 🤖 Model Used: Transformer (Deep Learning)

### Architecture:

- Input Sequence (24 × 6 features)
- Positional Encoding
- Transformer Encoder Layers
- Multi-Head Attention Mechanism
- Global Feature Aggregation
- Fully Connected Output Layer

### Why Transformer?

Transformer models use **attention mechanisms** to capture relationships between features and time steps more effectively than traditional models like LSTM.

---

## 📈 Model Evaluation

Since rainfall is highly imbalanced, the task was converted into **classification**:

- 0 → No Rain
- 1 → Rain

### Metrics Used:

- Accuracy
- Confusion Matrix
- Precision, Recall, F1-score

---

## 📊 Final Results (Transformer Model)

- ✅ **Accuracy:** 82.49%
- ✔ Model successfully identifies rainfall patterns
- ✔ Handles imbalance better than regression models

### Confusion Matrix:

```
[[17094  4932]
 [ 4731 28438]]
```

---

## 📉 Previous Approach (Regression – Not Effective)

### LSTM Model:

- RMSE ≈ 0.00024
- R² Score ≈ -2.38
- Correlation ≈ 0.07

### Transformer (Regression):

- Very poor performance (negative R²)

❗ Reason:
Rainfall data contains many zero values → regression fails to learn meaningful patterns.

---

## 📊 Visualization

Graphs are used to compare:

- Actual rainfall (Rain / No Rain)
- Predicted rainfall

This helps evaluate model performance visually.

---

## 🛠️ Technologies Used

- Python
- Pandas, NumPy
- Scikit-learn
- PyTorch (Transformer)
- TensorFlow (LSTM)
- Matplotlib

---

## 📁 Project Structure

```
Rainfall_Prediction/

│── leh_ERA5_hourly_2005 to 2025/
│── combine_data.py
│── split_data.py
│── transformer_model.py
│── lstm_model.py
│── correlation.py
│── train_data.csv
│── test_data.csv
│── README.md
```

---

## 🧠 Key Insights

- Rainfall prediction is challenging due to **data imbalance**
- Moisture (`tcwv`) and wind (`v10`) play important roles
- Transformer model effectively captures temporal dependencies
- Classification approach significantly improves performance

---

## 🏁 Conclusion

The Transformer-based classification model achieved **82% accuracy**, demonstrating strong performance in predicting rainfall occurrence.

Reframing the problem from regression to classification was crucial in handling the **sparse nature of rainfall data**.

---

## 🚀 Future Work

- Multi-step rainfall prediction (amount + occurrence)
- Use additional atmospheric variables
- Apply spatial-temporal models
- Hybrid models (classification + regression)
- Hyperparameter tuning for better accuracy

---

## 🙌 Acknowledgment

This project was developed as part of an internship to explore real-world applications of deep learning in weather prediction.

---
