# 🏡 Airbnb Price Prediction Web App

> *“Turning data into decisions.”*

An end-to-end Machine Learning web application that predicts **Airbnb listing prices** based on location, availability, reviews, and host-related features. The project covers the complete ML lifecycle — from data cleaning and feature engineering to model training, persistence, and real-time inference using **Streamlit**.

---

## 🚀 Live Features

* 📊 Cleaned and preprocessed real-world Airbnb dataset
* 🧠 Trained a high-performance **Random Forest Regressor** (R² ≈ **0.99**)
* 💾 Model persistence using `joblib`
* 🖥️ Interactive **Streamlit dashboard** for real-time price prediction
* 📌 Feature importance visualization for model explainability

---

## 🧩 Tech Stack

* **Language:** Python
* **Data Analysis:** Pandas, NumPy
* **Machine Learning:** Scikit-learn
* **Web App:** Streamlit
* **Model Persistence:** Joblib
* **Visualization:** Streamlit charts

---

## 📂 Project Structure

```
airbnb/
│
├── app.py                 # Streamlit application
├── train_model.py         # Model training script
├── model/
│   └── price_model.pkl    # Trained ML model
├── data/
│   └── cleaned_airbnb.csv # Cleaned dataset
└── README.md
```

---

## 🧠 Machine Learning Pipeline

1. **Data Cleaning & Preprocessing**

   * Handled missing values
   * Normalized column names
   * Selected high-impact numerical features

2. **Feature Engineering**

   * Location (latitude, longitude)
   * Availability and demand indicators
   * Host metrics and service fees

3. **Model Training**

   * Algorithm: Random Forest Regressor
   * Target variable transformed using `log1p` for stability
   * Evaluation metric: R² Score

4. **Model Deployment**

   * Saved trained model using `joblib`
   * Loaded model in Streamlit for inference
   * Reversed log transformation during prediction

---

## 📈 Model Performance

* **R² Score:** ~0.995
* Demonstrates strong predictive performance on unseen data

---

## 🖥️ Streamlit App Overview

The Streamlit app allows users to:

* Enter listing details (location, reviews, availability, fees)
* Predict Airbnb prices in real time
* View feature importance to understand pricing drivers

---

## ▶️ How to Run Locally

### 1. Clone the repository

```bash
git clone <repo-url>
cd airbnb
```

### 2. Install dependencies

```bash
pip install -r requirements.txt
```

### 3. Train the model

```bash
python train_model.py
```

### 4. Run the Streamlit app

```bash
streamlit run app.py
```

---

## 📌 Key Learnings

* Importance of feature selection in pricing models
* Handling skewed target variables using log transformation
* Separating training and inference for production-ready ML systems
* Deploying ML models using lightweight web frameworks

---

## 🔮 Future Improvements

* Add categorical feature encoding (room type, cancellation policy)
* Integrate interactive EDA visualizations
* Deploy on Streamlit Cloud
* Add model comparison and retraining support

---

## 👤 Author

**vaibhavi-padile**
Aspiring Data Scientist / ML Engineer

---

⭐ If you found this project useful, feel free to star the repository!
