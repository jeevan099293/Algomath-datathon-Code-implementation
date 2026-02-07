import pandas as pd
import numpy as np

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error

# =========================
# 1. Load Cleaned Dataset
# =========================
df = pd.read_csv("cleaned_project_management_dataset.csv")
print("Cleaned dataset loaded")

# =========================
# 2. Separate Features & Target
# =========================
X = df.drop(columns=[df.columns[-1]])   # last column = target
y = df[df.columns[-1]]

# =========================
# 3. Feature Scaling & Encoding
# =========================
num_features = X.select_dtypes(include=[np.number]).columns
cat_features = X.select_dtypes(exclude=[np.number]).columns

preprocessor = ColumnTransformer(
    transformers=[
        ("num", StandardScaler(), num_features),
        ("cat", OneHotEncoder(handle_unknown="ignore"), cat_features)
    ]
)

# =========================
# 4. Train-Test Split
# =========================
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

X_train_processed = preprocessor.fit_transform(X_train)
X_test_processed = preprocessor.transform(X_test)

print("Data preprocessing completed")

# =========================
# 5. Train Random Forest Model
# =========================
model = RandomForestRegressor(
    n_estimators=100,
    max_depth=10,
    random_state=42
)

model.fit(X_train_processed, y_train)
print("Model training completed")

# =========================
# 6. Evaluation
# =========================
predictions = model.predict(X_test_processed)

mae = mean_absolute_error(y_test, predictions)
rmse = np.sqrt(mean_squared_error(y_test, predictions))

print("MAE :", mae)
print("RMSE:", rmse)

# =========================
# 7. Inference (Sample Prediction)
# =========================
sample_prediction = model.predict(X_test_processed[:1])
print("Sample prediction:", sample_prediction)
