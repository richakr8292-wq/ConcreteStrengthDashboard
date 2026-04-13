# 🏗️ Concrete Strength Prediction Dashboard

## 📌 Project Overview

This project is an **end-to-end Machine Learning dashboard** built using **Streamlit** to predict the **compressive strength of concrete**.

It includes:
- Multiple ML models
- Statistical data analysis
- Model evaluation using multiple metrics
- Cross-validation
- Interactive visualizations
- Real-time prediction interface

---

## 🎯 Objective

To:
- Predict compressive strength of concrete using ML models
- Compare different algorithms
- Analyze dataset statistically
- Build an interactive dashboard for users

---

## 📂 Dataset Description

The dataset contains various features affecting concrete strength:

| Feature | Description |
|--------|------------|
| Cement | Amount of cement |
| Fly Ash | Industrial byproduct |
| Water | Water content |
| Superplasticizer | Chemical additive |
| Age | Age of concrete |
| etc. | Other material properties |

🎯 **Target Variable**: Compressive Strength

---

## ⚙️ Technologies Used

- Python 🐍
- Streamlit 🌐
- Pandas 📊
- NumPy 🔢
- Scikit-learn 🤖
- XGBoost 🚀
- Plotly 📈

---

## 🧠 Machine Learning Models Used

The following models are implemented:

1. **Linear Regression**
2. **Random Forest Regressor**
3. **Gradient Boosting Regressor**
4. **Support Vector Regressor (SVR)**
5. **XGBoost Regressor**

---

## 📊 Evaluation Metrics

Each model is evaluated using:

- **MAE (Mean Absolute Error)**  
  → Average prediction error  

- **RMSE (Root Mean Squared Error)**  
  → Penalizes large errors  

- **R² Score**  
  → Measures model accuracy (closer to 1 is better)

---

## 🔁 Cross Validation

- 5-fold cross-validation is used
- Ensures model robustness
- Reduces overfitting risk

---

## 📊 Data Analysis Features

The app includes full statistical analysis:

- Mean
- Median
- Mode
- Standard Deviation
- Variance
- Min / Max / Range
- Skewness
- Kurtosis
- Correlation Matrix
- Missing Values

---

## 📈 Visualizations

### 1. Model Comparison
- Bar chart using R² scores

### 2. Cross Validation Graph
- Shows model stability

### 3. Error Distribution
- Histogram of prediction errors

### 4. Residual Plot
- Shows difference between actual and predicted

### 5. Feature Importance
- Displays most important features (XGBoost)

### 6. Correlation Heatmap
- Shows relationships between variables

---

## 🔮 Prediction System

The app allows users to:

- Enter feature values using sliders
- Generate real-time predictions
- View categorized output:
  - Low strength
  - Medium strength
  - High strength

---

## 🎨 UI/UX Features

- Dark theme dashboard
- Animated gradient background
- Glassmorphism cards
- Interactive Plotly charts
- Responsive layout

---

## 🚀 How to Run the Project

### 1. Clone Repository
```bash
git clone <your-repo-link>
cd project-folder
```

### 2. Create Virtual Environment

```bash
python -m venv venv
```

### 3. Activate Environment

```bash
.\venv\Scripts\activate
```

### 4. Install Dependencies

```bash
pip install -r requirements.txt
```

### 5. Run App

```bash
streamlit run app.py
```

---

## 📌 Key Learnings

* Implemented multiple ML models
* Compared models using different metrics
* Learned cross-validation techniques
* Understood error analysis (residuals)
* Built full ML dashboard
* Improved UI/UX design


---

## 🔮 Future Improvements

* Hyperparameter tuning UI
* Model deployment (online)
* SHAP explainability
* Real-time data integration
