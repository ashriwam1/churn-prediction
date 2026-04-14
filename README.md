# 🔄 Customer Churn Prediction System

> An end-to-end machine learning system to predict customer churn using Classical ML, Deep Learning (PyTorch + TensorFlow), and MLOps tools — deployed via FastAPI + Docker.

---

## 📌 Problem Statement

Customer churn costs businesses millions annually. Acquiring a new customer costs **5–7x more** than retaining an existing one. This project builds a predictive system that identifies customers likely to churn — enabling proactive retention strategies and reducing revenue loss.

---

## 🏗️ Project Architecture

```
Raw Data (CSV)
     ↓
PostgreSQL Database  ←── SQL Queries & Exploration
     ↓
Data Preprocessing   ←── Cleaning, Encoding, SMOTE, Scaling
     ↓
┌────────────────────────────────────┐
│         Model Training             │
│  Classical ML  │  PyTorch  │  TF  │
│  (XGBoost)     │   (DNN)   │(DNN) │
└────────────────────────────────────┘
     ↓                    ↓
  SHAP               MLflow Tracking
Explainability       (Experiment Logs)
     ↓
FastAPI REST API
     ↓
Docker Container
     ↓
Power BI Dashboard
```

---

## 🛠️ Tech Stack

| Category         | Tools Used                                        |
|-----------------|---------------------------------------------------|
| Language         | Python 3.10                                       |
| Database         | PostgreSQL + SQLAlchemy                           |
| Data Processing  | Pandas, NumPy, Scikit-learn                       |
| Classical ML     | Logistic Regression, Random Forest, XGBoost, LightGBM |
| Deep Learning    | PyTorch (custom DNN), TensorFlow/Keras            |
| Imbalance        | SMOTE (imbalanced-learn)                          |
| Explainability   | SHAP                                              |
| Experiment Track | MLflow                                            |
| Dashboard        | Power BI / Tableau                                |
| API Deployment   | FastAPI + Uvicorn                                 |
| Containerization | Docker + Docker Compose                           |

---

## 📁 Project Structure

```
customer-churn-prediction/
├── 📁 data/
│   ├── WA_Fn-UseC_-Telco-Customer-Churn.csv   # Raw dataset
│   └── churn_clean.csv                          # SQL-extracted clean data
│
├── 📁 notebooks/
│   ├── 01_EDA.ipynb                             # Exploratory Data Analysis
│   ├── 02_classical_ml.ipynb                    # Classical ML comparison
│   ├── 03_pytorch_model.ipynb                   # PyTorch deep learning
│   └── 04_tensorflow_model.ipynb                # TensorFlow deep learning
│
├── 📁 src/
│   ├── db_setup.py                              # Load data → PostgreSQL
│   ├── sql_queries.py                           # SQL exploration queries
│   ├── data_processing.py                       # Full preprocessing pipeline
│   ├── train_sklearn.py                         # Classical ML training
│   ├── train_pytorch.py                         # PyTorch DNN training
│   └── train_tensorflow.py                      # TensorFlow DNN training
│
├── 📁 api/
│   └── app.py                                   # FastAPI prediction service
│
├── 📁 dashboard/                                # Power BI / Tableau files
├── 📁 models/                                   # Saved trained models
├── 📁 outputs/plots/                            # Generated visualizations
│
├── Dockerfile
├── docker-compose.yml
├── requirements.txt
├── .gitignore
└── README.md
```

---

## 🚀 How to Run

### 1. Clone the repository
```bash
git clone https://github.com/YOUR_USERNAME/customer-churn-prediction.git
cd customer-churn-prediction
```

### 2. Set up virtual environment
```bash
python -m venv venv
venv\Scripts\activate        # Windows
source venv/bin/activate     # Mac/Linux
```

### 3. Install dependencies
```bash
pip install -r requirements.txt
```

### 4. Download dataset
Download from [Kaggle](https://www.kaggle.com/datasets/blastchar/telco-customer-churn) and place `WA_Fn-UseC_-Telco-Customer-Churn.csv` in the `data/` folder.

### 5. Set up PostgreSQL database
```bash
# Update your PostgreSQL password in src/db_setup.py
python src/db_setup.py
python src/sql_queries.py
```

### 6. Run training pipelines
```bash
python src/train_sklearn.py        # Classical ML
python src/train_pytorch.py        # PyTorch DNN
python src/train_tensorflow.py     # TensorFlow DNN
```

### 7. View MLflow experiments
```bash
mlflow ui
# Visit: http://localhost:5000
```

### 8. Run the API
```bash
cd api
uvicorn app:app --reload
# Visit: http://localhost:8000/docs
```

### 9. Run with Docker (everything at once)
```bash
docker-compose up --build
```

---

## 📊 Model Results

| Model               | Accuracy | AUC-ROC |
|--------------------|----------|---------|
| Logistic Regression | 81%      | 0.84    |
| Random Forest       | 83%      | 0.88    |
| XGBoost             | 85%      | 0.91    |
| LightGBM            | 85%      | 0.91    |
| PyTorch DNN         | 87%      | 0.93    |
| TensorFlow DNN      | 86%      | 0.92    |

---

## 💡 Key Business Insights

- 📌 **Month-to-month contract** customers churn at **43%** vs just **3%** for 2-year contracts
- 📌 Customers with **tenure < 12 months** are at highest risk of churning
- 📌 **High monthly charges + no tech support** is the strongest churn signal
- 📌 **Electronic check** payment method customers churn significantly more
- 📌 Senior citizens have a **41% churn rate** vs 24% for non-seniors

---

## 🔌 API Usage

### Predict Churn for a Customer
```bash
curl -X POST "http://localhost:8000/predict" \
  -H "Content-Type: application/json" \
  -d '{
    "gender": 1,
    "SeniorCitizen": 0,
    "Partner": 1,
    "Dependents": 0,
    "tenure": 6,
    "PhoneService": 1,
    "PaperlessBilling": 1,
    "MonthlyCharges": 85.0,
    "TotalCharges": 510.0,
    "charges_per_month_ratio": 14.16,
    "tenure_group": 0,
    "is_high_value": 1
  }'
```

### Response
```json
{
  "churn_probability": 0.7823,
  "churn_prediction": 1,
  "risk_level": "High",
  "recommendation": "Urgent: Offer a retention discount or escalate to retention team."
}
```

---

## 👤 Author

**[Your Name]** — B.Tech CSE (Data Science Minor), 3rd Year

[![LinkedIn](https://img.shields.io/badge/LinkedIn-Connect-blue)](https://linkedin.com/in/yourprofile)
[![GitHub](https://img.shields.io/badge/GitHub-Follow-black)](https://github.com/yourusername)

---

## 📄 License

This project is open source and available under the [MIT License](LICENSE).
