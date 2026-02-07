import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.linear_model import LinearRegression

# =====================================================
# MATHEMATICAL EVALUATION FUNCTIONS
# =====================================================

def MAE(y_true, y_pred):
    return np.mean(np.abs(y_true - y_pred))

def MSE(y_true, y_pred):
    return np.mean((y_true - y_pred) ** 2)

def RMSE(y_true, y_pred):
    return np.sqrt(MSE(y_true, y_pred))

def R2_SCORE(y_true, y_pred):
    ss_res = np.sum((y_true - y_pred) ** 2)
    ss_tot = np.sum((y_true - np.mean(y_true)) ** 2)
    return 1 - (ss_res / ss_tot)

# =========================
# 1. Load dataset
# =========================
df = pd.read_csv("cleaned_project_management_dataset.csv")
print("Dataset loaded")

# =========================
# 2. FEATURE ENGINEERING (KEY UPGRADE)
# =========================
if "Shipping_Cost" in df.columns and "Task_Count" in df.columns:
    df["Cost_per_Task"] = df["Shipping_Cost"] / (df["Task_Count"] + 1)

if "Task_Count" in df.columns and "Team_Size" in df.columns:
    df["Workload"] = df["Task_Count"] / (df["Team_Size"] + 1)

if "Team_Performance_Score" in df.columns and "Avg_Team_Experience_Years" in df.columns:
    df["Efficiency"] = df["Team_Performance_Score"] * df["Avg_Team_Experience_Years"]

# =========================
# 3. Features & target
# =========================
X = df.drop(columns=[df.columns[-1]])
y = df[df.columns[-1]]

# 🔥 TARGET TRANSFORMATION
y_log = np.log1p(y)

num_features = X.select_dtypes(include=[np.number]).columns
cat_features = X.select_dtypes(exclude=[np.number]).columns

preprocessor = ColumnTransformer([
    ("num", StandardScaler(), num_features),
    ("cat", OneHotEncoder(handle_unknown="ignore"), cat_features)
])

X_train, X_test, y_train, y_test = train_test_split(
    X, y_log, test_size=0.2, random_state=42
)

X_train_p = preprocessor.fit_transform(X_train)
X_test_p = preprocessor.transform(X_test)

# =========================
# 4. TRAIN STRONGER MODEL
# =========================
model = GradientBoostingRegressor(
    n_estimators=300,
    learning_rate=0.05,
    max_depth=4,
    random_state=42
)
model.fit(X_train_p, y_train)

# =========================
# 5. Predictions (inverse log)
# =========================
pred_log = model.predict(X_test_p)
predictions = np.expm1(pred_log)
y_test_actual = np.expm1(y_test)

# =========================
# 6. Evaluation
# =========================
print("\nImproved Model Results")
print("MAE :", MAE(y_test_actual, predictions))
print("RMSE:", RMSE(y_test_actual, predictions))
print("R2  :", R2_SCORE(y_test_actual, predictions))

# =========================
# 7. Visualization
# =========================
plt.figure(figsize=(12, 5))

plt.subplot(1, 2, 1)
plt.scatter(y_test_actual, predictions)
plt.xlabel("Actual Delivery Time")
plt.ylabel("Predicted Delivery Time")
plt.title("Prediction vs Actual (Improved)")

plt.subplot(1, 2, 2)
errors = y_test_actual - predictions
plt.hist(errors, bins=30)
plt.xlabel("Prediction Error")
plt.ylabel("Frequency")
plt.title("Error Distribution (Improved)")

plt.tight_layout()
plt.show()
