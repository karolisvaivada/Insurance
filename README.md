# Travel Insurance Prediction Project

## 📘 Overview
This project analyzes factors influencing customer decisions to purchase travel insurance. It includes:
- Data quality checks  
- Exploratory Data Analysis (EDA)  
- Anomaly detection  
- Hypothesis testing  
- Baseline model comparison  
- Hyperparameter tuning  
- Engineered cross-features  
- Ensemble modeling  
- Generalization diagnostics  

All processing is modularized inside `src/func_data.py`.

---

## 📁 Repository Structure
```
kvaiva-DS.v2.5.3.1.5/
│
├── README.md                 # Project documentation
├── requirements.txt          # Dependencies
│
├── src/
│   ├── func_data.py          # Data cleaning, EDA, ML, tuning, ensemble logic
│   ├── travel_insurance.ipynb# Main notebook
│   └── dataset/
│       └── travel_insurance.xlsx
│
└── venv/                     # Virtual environment (ignored by git)
```

---

## 📊 Dataset Summary
The dataset contains demographic, travel behavior, and health information, with the target variable `TravelInsurance` (0 = No, 1 = Yes).

### Features
| Feature | Description | Type |
|--------|-------------|------|
| Age | Customer age | Numerical |
| AnnualIncome | Yearly income | Numerical |
| FamilyMembers | Household size | Numerical |
| Employment Type | Government / Private | Categorical |
| GraduateOrNot | Graduate indicator | Binary |
| FrequentFlyer | Loyalty program | Binary |
| EverTravelledAbroad | Travel history | Binary |
| ChronicDiseases | Health condition | Binary |
| TravelInsurance | Purchased insurance | Target |

---

## 🛠 Data Cleaning Workflow (func_data.py)
Key steps:
- Remove duplicate entries  
- Normalize binary values (Yes/No → 1/0)  
- Encode categorical columns  
- Detect anomalies using IQR and Z-score  
- Validate binary column consistency  
- Prepare data for ML pipelines  

---

## 🧩 Engineered Cross-Features
Created to uncover deeper relationships:
- Income tiers: `HighIncome`, `VeryHighIncome`
- `IncomePerFamilyMember`
- `Income_Age_Interaction`
- Age segmentation: `AgeBucket`
- Behavior combinations:
  - `FrequentFlyer_Abroad`
  - `FrequentFlyer_Graduate`
  - `Chronic_Flyer`
- Employment interactions:
  - `Private_Graduate`
  - `Private_HighIncome`
- Risk-focused:  
  - `HighIncome_Age25_34`

These significantly improved boosted models.

---

## 🤖 Modeling Pipeline
### Baseline Models
- Logistic Regression  
- Random Forest  
- Gradient Boosting  
- KNN  
- Naive Bayes  
- Support Vector Machine  
- Extra Trees  

### Hyperparameter Tuning
Performed with **GridSearchCV + 5-Fold Cross-Validation**.

### Ensemble Model
Weighted ensemble blending:
- XGBoost  
- Random Forest  
- Gradient Boosting  
- Logistic Regression  

---

## 🏆 Final Performance
### XGBoost (Best Tuned Model)
- **ROC‑AUC:** 0.756  
- Strong income‑based decision patterns.

### Ensemble Model
- **Test ROC-AUC:** 0.711  
- **Generalization:** GOOD  
- Low overfitting and stable behavior.

---

## 📈 Key Insights
- Income is the strongest factor in predicting purchase likelihood.
- Frequent flyers and customers who traveled abroad show elevated uptake.
- Education + employment interactions create strong cross-signals.
- Engineered features boosted performance and improved generalization.

---

## ▶️ How to Run
1. Install dependencies:
```
pip install -r requirements.txt
```
2. Launch the notebook:
```
jupyter notebook src/travel_insurance.ipynb
```
3. Or import utility functions:
```python
from func_data import *
```

---

## 📜 License
This project is for educational and portfolio use.

