# ============================================================
# FILE: GITHUB_UPLOAD_GUIDE.md
# PURPOSE: Step-by-step guide to push this project to GitHub
# ============================================================

# 🐙 HOW TO UPLOAD THIS PROJECT TO GITHUB

Follow these steps EXACTLY — copy-paste each command.

---

## STEP 1: Install Git (if not already installed)
Download from: https://git-scm.com/downloads
Verify: git --version

---

## STEP 2: Configure Git (first time only)
git config --global user.name "Your Name"
git config --global user.email "your@email.com"

---

## STEP 3: Create GitHub Repository
1. Go to https://github.com
2. Click the "+" icon → "New repository"
3. Name: customer-churn-prediction
4. Set to: PUBLIC
5. ❌ Do NOT check "Add README" (we have our own)
6. ❌ Do NOT check "Add .gitignore" (we have our own)
7. Click "Create repository"

---

## STEP 4: Open Terminal in Your Project Folder
cd path/to/customer-churn-prediction

---

## STEP 5: Initialize & Push to GitHub
# Initialize git
git init

# Add all files
git add .

# First commit
git commit -m "🚀 Initial commit - Customer Churn Prediction Project"

# Connect to GitHub (replace YOUR_USERNAME)
git remote add origin https://github.com/YOUR_USERNAME/customer-churn-prediction.git

# Push to GitHub
git branch -M main
git push -u origin main

---

## STEP 6: After Each Phase, Commit Progress
# Phase 2 done:
git add .
git commit -m "✅ Phase 2: EDA complete - found key churn patterns"
git push

# Phase 3 done:
git add .
git commit -m "✅ Phase 3: Classical ML - XGBoost achieved 85% accuracy"
git push

# Phase 4 done:
git add .
git commit -m "✅ Phase 4: PyTorch DNN - 87% accuracy, 0.93 AUC-ROC"
git push

# Phase 5 done:
git add .
git commit -m "✅ Phase 5: SHAP explainability added"
git push

# Phase 7 done:
git add .
git commit -m "✅ Phase 7: FastAPI + Docker deployment complete"
git push

---

## STEP 7: Verify on GitHub
1. Go to: https://github.com/YOUR_USERNAME/customer-churn-prediction
2. You should see all files and your README rendered beautifully
3. Copy the URL — this goes on your CV!

---

## CV FORMAT:
Customer Churn Prediction System | GitHub                 Nov '25
• Built end-to-end churn prediction system on 7K+ telecom records...
• GitHub: github.com/YOUR_USERNAME/customer-churn-prediction
• Tech: Python, SQL, PostgreSQL, XGBoost, PyTorch, TensorFlow, 
        FastAPI, Docker, MLflow, Power BI
