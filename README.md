# 🚗 CO2 Emission Prediction using Deep Learning (CarbonMLP + XAI)

## 📌 Overview

This project focuses on predicting **vehicle CO₂ emissions (g/km)** using a deep learning model inspired by research on **CarbonMLP** and enhanced with **Explainable AI (XAI)** techniques.

The model learns relationships between vehicle attributes such as engine size, fuel consumption, and transmission type to accurately estimate emissions.

---

## 🎯 Objectives

* Build a **highly accurate regression model** for CO₂ prediction
* Implement a **deep neural network (MLP)**
* Apply **Explainable AI (SHAP)** to interpret predictions
* Create a **reproducible ML pipeline**

---

## 📊 Dataset

* Source: Canadian Government Open Data (via Kaggle)
* Size: ~7385 rows × 12 columns
* Type: **Tabular dataset (non-image)**

### Features:

* Make (Manufacturer)
* Model
* Vehicle Class
* Engine Size (L)
* Cylinders
* Transmission
* Fuel Type
* Fuel Consumption (City / Highway / Combined)

### Target:

* **CO₂ Emissions (g/km)**

---

## 🧠 Model Architecture (CarbonMLP)

A lightweight deep learning model:

```
Input Layer
   ↓
Dense (128 neurons, ReLU)
   ↓
Dense (64 neurons, ReLU)
   ↓
Dense (32 neurons, ReLU)
   ↓
Output Layer (1 neuron, Linear)
```

### ⚙️ Training Configuration:

* Optimizer: Adam
* Loss: Mean Squared Error (MSE)
* Batch Size: 8
* Epochs: 100
* Validation: 80/20 split

---

## 📈 Performance

| Metric   | Value  |
| -------- | ------ |
| R² Score | ~0.993 |
| RMSE     | ~4.9   |
| MAPE     | ~1.5%  |

✅ Indicates **high accuracy and strong generalization**

---

## 🔍 Explainable AI (XAI)

We used **SHAP (SHapley Additive Explanations)** to:

* Interpret model predictions
* Identify most important features
* Understand feature impact on CO₂ emissions

---

## 🏗️ Project Structure

```
HS308/
│── carbon_mlp_model.h5     # Trained deep learning model
│── preprocessor.pkl        # Data preprocessing pipeline
│── Hs308.ipynb             # Training notebook
│── README.md               # Project documentation
```

---

## 🚀 How to Use the Model

### 1️⃣ Install Dependencies

```bash
pip install pandas numpy scikit-learn tensorflow joblib
```

---

### 2️⃣ Load Model & Preprocessor

```python
import joblib
import tensorflow as tf
import pandas as pd

# Load model
model = tf.keras.models.load_model("carbon_mlp_model.h5")

# Load preprocessor
preprocessor = joblib.load("preprocessor.pkl")
```

---

### 3️⃣ Prepare Input Data

Example:

```python
data = pd.DataFrame([{
    "Make": "ACURA",
    "Model": "ILX",
    "Vehicle Class": "COMPACT",
    "Engine Size(L)": 2.0,
    "Cylinders": 4,
    "Transmission": "AS5",
    "Fuel Type": "Z",
    "Fuel Consumption City (L/100 km)": 9.9,
    "Fuel Consumption Hwy (L/100 km)": 6.7,
    "Fuel Consumption Comb (L/100 km)": 8.5
}])
```

---

### 4️⃣ Preprocess + Predict

```python
X = preprocessor.transform(data)
prediction = model.predict(X)

print("Predicted CO2 Emission:", prediction[0][0], "g/km")
```

---

## 📌 Key Learnings

* Deep learning can effectively model **non-linear relationships**
* Proper preprocessing is critical for performance
* XAI (SHAP) helps convert black-box models into interpretable systems

