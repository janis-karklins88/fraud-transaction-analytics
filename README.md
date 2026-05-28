## Fraud Transaction Analytics

### Overview
Fraud transaction analysis project using Python, pandas, visual exploration, and machine learning. The goal is to identify transaction patterns linked to fraud and compare baseline classification models.

### Objectives
- Load and clean raw transaction data.
- Explore fraud patterns by category, time, location, merchant, and amount.
- Engineer useful modeling features.
- Train and compare fraud detection models.
- Review false positives and false negatives for model interpretation.

### Dataset
The project uses the `fraudTrain.csv` and `fraudTest.csv` transaction datasets.

Local data files are not tracked in Git because they are large. Place them under:

```text
data/raw/
```

### Data Cleaning & Preparation
- Removed the extra `Unnamed: 0` index column.
- Converted transaction time and date of birth to datetime values.
- Created transaction hour, day, month, year, and customer age.
- Saved the cleaned training data to `data/processed/transactions_cleaned.csv`.

### Exploratory Data Analysis
- Fraud is rare, creating a highly imbalanced classification problem.
- Online shopping and some grocery/misc categories show higher fraud rates.
- Fraudulent transactions tend to have higher amounts.
- Fraud rates appear higher late at night and around midnight.
- State-level differences require caution because smaller samples create wider uncertainty.

![Fraud Class Balance](docs/images/fraud-class-balance.png)

![Fraud Rate by Category](docs/images/fraud-rate-category.png)

### Feature Engineering
Model features include:

- Transaction amount
- Gender
- Category
- City population
- Transaction hour and month
- Customer age
- Seconds since previous transaction for the same card

Categorical features are encoded with one-hot encoding.

### Modeling
Two models are trained:

- Logistic Regression with balanced class weights
- Random Forest with balanced class weights

Numeric features are scaled with `StandardScaler`. Random Forest is the stronger model in this project.

### Results
Current Random Forest performance:

```text
Precision: 0.972
Recall:    0.789
F1 score:  0.871
ROC AUC:   0.993
```

Logistic Regression catches many fraud cases but produces many false positives.

![Random Forest Confusion Matrix](docs/images/random-forest-confusion-matrix.png)

### Key Findings
- Transaction amount is the most important model feature.
- Transaction hour and time since last transaction are also important.
- Random Forest captures nonlinear fraud patterns better than Logistic Regression.
- False positives often look similar to true fraud cases, especially for high-value or rapid transactions.

![Random Forest Feature Importance](docs/images/feature-importance.png)

### Business Implications
- Random Forest can reduce false alarms while still catching many fraud cases.
- Missed fraud cases remain important and should be reviewed separately.
- Fraud probability can help rank transactions by risk instead of only using hard predictions.

### Future Improvements
- Use a time-based train/test split.
- Tune classification thresholds.
- Add precision-recall curve analysis.
- Try additional models such as gradient boosting.
- Move reusable preprocessing and feature logic into `src/`.

### Technologies Used
- Python
- pandas, NumPy
- matplotlib, seaborn
- scikit-learn
- Jupyter notebooks
