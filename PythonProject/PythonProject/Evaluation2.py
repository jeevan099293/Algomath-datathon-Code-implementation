import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression

# =====================================================
# MATHEMATICAL EVALUATION FUNCTIONS (EXPLICIT FORMULAS)
# =====================================================

def MAE(y_true, y_pred):
    """
    MAE = (1/n) * Σ |y - ŷ|
    """
    return np.mean(np.abs(y_true - y_pred))


def MSE(y_true, y_pred):
    """
    MSE = (1/n) * Σ (y - ŷ)²
    """
    return np.mean((y_true - y_pred) ** 2)


def RMSE(y_true, y_pred):
    """
    RMSE = √MSE
    """
    return np.sqrt(MSE(y_true, y_pred))


def R2_SCORE(y_true, y_pred):
    """
    R² = 1 - (SS_res / SS_tot)
    """
    ss_res = np.sum((y_true - y_pred) ** 2)
    ss_tot = np.sum((y_true - np.mean(y_true)) ** 2)
    return 1 - (ss_res / ss_tot)


# =========================
# 1. Load cleaned dataset
# =========================
df = pd.read_csv("cleaned_project_management_dataset.csv")
print("Cleaned dataset loaded for evaluation")

# =========================
# 2. Features & target
# =========================
X = df.drop(columns=[df.columns[-1]])
y = df[df.columns[-1]]

num_features = X.select_dtypes(include=[np.number]).columns
cat_features = X.select_dtypes(exclude=[np.number]).columns

preprocessor = ColumnTransformer([
    ("num", StandardScaler(), num_features),
    ("cat", OneHotEncoder(handle_unknown="ignore"), cat_features)
])

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

X_train_p = preprocessor.fit_transform(X_train)
X_test_p = preprocessor.transform(X_test)

# =========================
# 3. Train Random Forest Model
# =========================
rf = RandomForestRegressor(
    n_estimators=100,
    max_depth=10,
    random_state=42
)
rf.fit(X_train_p, y_train)
rf_preds = rf.predict(X_test_p)

# =========================
# 4. Baseline Linear Regression
# =========================
baseline = LinearRegression()
baseline.fit(X_train_p, y_train)
base_preds = baseline.predict(X_test_p)

# =========================
# 5. Evaluation Metrics (USING MATH FORMULAS)
# =========================
print("\nRandom Forest Results")
print("MAE :", MAE(y_test.values, rf_preds))
print("RMSE:", RMSE(y_test.values, rf_preds))
print("R2  :", R2_SCORE(y_test.values, rf_preds))

print("\nBaseline (Linear Regression) RMSE:")
print(RMSE(y_test.values, base_preds))

# =========================
# 6. Visualization
# =========================
plt.figure(figsize=(12, 5))

plt.subplot(1, 2, 1)
plt.scatter(y_test, rf_preds)
plt.xlabel("Actual Delivery Time")
plt.ylabel("Predicted Delivery Time")
plt.title("Prediction vs Actual")

plt.subplot(1, 2, 2)
errors = y_test.values - rf_preds
plt.hist(errors, bins=30)
plt.xlabel("Prediction Error")
plt.ylabel("Frequency")
plt.title("Error Distribution")

plt.tight_layout()
plt.show()

# =========================
# 7. Feature Importance
# =========================
feature_names = preprocessor.get_feature_names_out()
importances = rf.feature_importances_

fi = pd.DataFrame({
    "Feature": feature_names,
    "Importance": importances
}).sort_values(by="Importance", ascending=False)

print("\nTop 10 Important Features")
print(fi.head(10))


