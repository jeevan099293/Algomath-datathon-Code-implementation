import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer

# =========================
# 1. Load Dataset
# =========================
path = r"C:\Users\asrit\Downloads\project_management_augmented_dataset.csv"
df = pd.read_csv(path)

print("\n--- RAW DATA PREVIEW ---")
print(df.head())
print(df.info())

# =========================
# 2. Handling Missing Values
# =========================
for col in df.columns:
    if df[col].dtype in [np.float64, np.int64]:
        df[col] = df[col].fillna(df[col].median())
    else:
        df[col] = df[col].fillna(df[col].mode()[0])

print("\n--- AFTER MISSING VALUE HANDLING ---")
print(df.isnull().sum())

# =========================
# 3. Outlier Detection (IQR)
# =========================
numeric_cols = df.select_dtypes(include=[np.number]).columns

for col in numeric_cols:
    Q1 = df[col].quantile(0.25)
    Q3 = df[col].quantile(0.75)
    IQR = Q3 - Q1
    df[col] = np.clip(df[col], Q1 - 1.5*IQR, Q3 + 1.5*IQR)

print("\n--- AFTER OUTLIER TREATMENT ---")
print(df.describe())

# =========================
# 4. Feature Scaling & Encoding
# =========================
X = df.drop(columns=[df.columns[-1]])   # last column as target
y = df[df.columns[-1]]

num_features = X.select_dtypes(include=[np.number]).columns
cat_features = X.select_dtypes(exclude=[np.number]).columns

preprocessor = ColumnTransformer(
    transformers=[
        ("num", StandardScaler(), num_features),
        ("cat", OneHotEncoder(handle_unknown="ignore"), cat_features)
    ]
)

# =========================
# 5. Train-Test Split
# =========================
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

X_train_processed = preprocessor.fit_transform(X_train)
X_test_processed = preprocessor.transform(X_test)

print("\n--- FINAL OUTPUT SHAPES ---")
print("X_train:", X_train_processed.shape)
print("X_test :", X_test_processed.shape)

# =========================
# 6. Save Cleaned Dataset
# =========================
df.to_csv("cleaned_project_management_dataset.csv", index=False)
print("\nCleaned dataset saved as cleaned_project_management_dataset.csv")
