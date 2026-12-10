# Customer Churn Prediction

Predicting whether a bank customer will exit a financial institution based on customer demographics, account balance, credit score, product usage and account activity.

![Python](https://img.shields.io/badge/Python-3.10+-3776AB?logo=python&logoColor=white)
![scikit-learn](https://img.shields.io/badge/scikit--learn-F7931E?logo=scikit-learn&logoColor=white)
![XGBoost](https://img.shields.io/badge/XGBoost-189FDD)
![LightGBM](https://img.shields.io/badge/LightGBM-2E7D32)
![CatBoost](https://img.shields.io/badge/CatBoost-FFCC00)

This is a binary classification problem from a Kaggle competition, evaluated using **F1 Score**. I started with Logistic Regression as a baseline, compared 12 model configurations, experimented with probability threshold tuning, and achieved an **F1 Score of 0.64610** using a hyperparameter-tuned Gradient Boosting classifier.

[Notebook](notebook.ipynb)

---

## Results

| Model | F1 (Default Threshold) | F1 (Tuned Threshold) |
|---|---:|---:|
| **Gradient Boosting (Tuned)** | **0.60664** | **0.64610** |
| LightGBM (Tuned) | 0.60489 | 0.64494 |
| CatBoost + LightGBM Ensemble | 0.59969 | 0.64481 |
| Gradient Boosting | 0.60203 | 0.64387 |
| XGBoost (Tuned) | 0.60133 | 0.64386 |
| XGBoost | 0.60639 | 0.64382 |
| CatBoost | 0.59667 | 0.64338 |
| LightGBM | 0.60473 | 0.64249 |
| Decision Tree | 0.60104 | 0.63447 |
| AdaBoost | 0.56899 | 0.62951 |
| KNN | 0.55548 | 0.61533 |
| Logistic Regression | 0.46103 | 0.56324 |

**Best Model:** Gradient Boosting (Tuned)

- Validation F1 Score: **0.64610**
- Optimal Probability Threshold: **0.34**
- Precision: 0.64349
- Recall: 0.64873

All model scores are from the same 80/20 stratified train-validation split. The best threshold was selected using validation predictions, rather than the default 0.50 threshold.

![Model comparison](images/model-comparison.png)

---

## What the data says

- **Age is a strong churn indicator.** Customers who exited were older on average (approximately 44 years) compared to customers who stayed (approximately 37 years).
- **Geography matters.** Germany has a significantly higher customer exit rate (approximately 38%) compared to France and Spain (approximately 17% each).
- **Product count has a non-linear relationship with churn.** Customers with two products have a relatively low exit rate, while customers with one, three or four products show considerably higher exit rates.
- **Activity status matters.** Inactive customers have a higher exit rate (approximately 30%) than active customers (approximately 12%).
- **Gender differences:** Female customers show a higher exit rate (approximately 28%) compared to male customers (approximately 16%).
- **Class imbalance:** Approximately 79% of customers stay, while 21% exit. Therefore, F1 Score is more informative than relying on accuracy alone.

![Exploratory analysis](images/eda.png)

---

## Approach

**1. Data cleaning**

- Loaded training and test datasets containing 90,000 and 30,000 records respectively.
- Handled missing numerical values (`acc_balance`, `credit_score`, `prod_count`) using the training-set median.
- Handled missing categorical values in `country` using the training-set mode.
- Removed 4 duplicate training records based on all columns except `id`.
- Identified outliers using the IQR method.
- Retained valid outliers because they represented plausible customer characteristics rather than data-entry errors.

**2. Exploratory Data Analysis (EDA)**

- Analyzed customer exit distribution.
- Studied relationships between age, country, gender, product count and activity status with customer churn.
- Examined numerical feature correlations using a heatmap.
- Used boxplots and distribution plots to understand feature patterns and outliers.

**3. Feature preprocessing**

- Standardized numerical features using `StandardScaler`.
- Applied One-Hot Encoding to categorical features (`country`, `gender`).
- Used `ColumnTransformer` to combine numerical and categorical preprocessing.
- Split the data into training and validation sets using an 80/20 stratified split with `random_state=42`.

**4. Model experimentation**

Compared the following classification algorithms:

- Logistic Regression
- K-Nearest Neighbors (KNN)
- Decision Tree
- AdaBoost
- Gradient Boosting
- XGBoost
- LightGBM
- CatBoost
- CatBoost + LightGBM Ensemble

Also experimented with hyperparameter tuning using `RandomizedSearchCV` for LightGBM, XGBoost and Gradient Boosting.

**5. Probability threshold optimization**

- Evaluated model predictions using the default probability threshold of 0.50.
- Experimented with thresholds between 0.10 and 0.90.
- Selected the threshold that maximized validation F1 Score.
- Improved the baseline Logistic Regression F1 from 0.46103 to 0.56324 through threshold tuning.
- Achieved the highest validation F1 of 0.64610 using tuned Gradient Boosting.

**6. Final model and prediction**

- Selected the hyperparameter-tuned Gradient Boosting classifier.
- Used the optimized probability threshold of 0.34.
- Generated predictions for 30,000 test records.
- Exported predictions as `submission.csv` with `id` and `exit_status` columns.

---

## Project structure

```text
customer-churn-prediction/
│
├── notebook.ipynb
├── requirements.txt
├── README.md
└── images/
    ├── eda.png
    └── model-comparison.png
```

## Run it yourself

```bash
git clone https://github.com/<your-username>/Customer-Churn-Prediction.git
cd Customer-Churn-Prediction
pip install -r requirements.txt
```

1. Download the training and test datasets from the Kaggle competition.
2. Update the dataset paths in the notebook to match your local environment.
3. Run all cells to perform data preprocessing, model training, evaluation and prediction generation.

## Tech stack

Python, Pandas, NumPy, Scikit-learn, XGBoost, LightGBM, CatBoost, Matplotlib, Seaborn

## Author

**Tushar Patel** · [GitHub](https://github.com/tusharpatel0701) · [LinkedIn](https://www.linkedin.com/)
