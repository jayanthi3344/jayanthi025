import os
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.metrics import accuracy_score, classification_report
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

# 1. Load raw dataset (place raw-dataset.csv in the repo root)
dataset_path = "raw-dataset.csv"
if not os.path.exists(dataset_path):
    raise FileNotFoundError(
        f"Missing '{dataset_path}'. Add it to the repository or generate a sample CSV."
    )

df = pd.read_csv(dataset_path)

# 2. Strip whitespace from column names
df.columns = df.columns.str.strip()
print("Original Dataset:")
print(df.head())
print("\nMissing Values:")
print(df.isnull().sum())

target_col = "Target"
X = df.drop(target_col, axis=1)
y = df[target_col]

# 3. Identify numerical and categorical columns
numerical_features = X.select_dtypes(include=["int64", "float64"]).columns
categorical_features = X.select_dtypes(include=["object", "category", "bool"]).columns

print("\nNumerical Features:", list(numerical_features))
print("Categorical Features:", list(categorical_features))

# 4. Numerical preprocessing pipeline
numerical_pipeline = Pipeline(
    steps=[
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
    ]
)

# 5. Categorical preprocessing pipeline
categorical_pipeline = Pipeline(
    steps=[
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("encoder", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
    ]
)

# 6. Combine pipelines
preprocessor = ColumnTransformer(
    transformers=[
        ("num", numerical_pipeline, numerical_features),
        ("cat", categorical_pipeline, categorical_features),
    ]
)

# 7. Complete ML pipeline
model_pipeline = Pipeline(
    steps=[
        ("preprocessor", preprocessor),
        ("model", RandomForestClassifier(n_estimators=100, random_state=42)),
    ]
)

# 8. Split dataset (drop rows where y is NaN before stratification)
nan_in_y_indices = y[y.isna()].index
X_cleaned = X.drop(nan_in_y_indices)
y_cleaned = y.drop(nan_in_y_indices)

X_train, X_test, y_train, y_test = train_test_split(
    X_cleaned,
    y_cleaned,
    test_size=0.2,
    random_state=42,
    stratify=y_cleaned,
)

# 9. Train
model_pipeline.fit(X_train, y_train)

# 10 & 11. Predict & evaluate
y_pred = model_pipeline.predict(X_test)
accuracy = accuracy_score(y_test, y_pred)
print("\nModel Accuracy:", accuracy)
print("\nClassification Report:")
print(classification_report(y_test, y_pred))

# 12. Predict on new raw data (must match training feature columns)
new_data = pd.DataFrame(
    {
        "Age": [35, 50],
        "Salary": [50000, None],
        "Department": ["IT", "HR"],
        "City": ["Hyderabad", None],
    }
)
print("\nNew Raw Data:")
print(new_data)

# Only run prediction if columns align with X
if set(numerical_features).union(set(categorical_features)).issubset(new_data.columns):
    predictions = model_pipeline.predict(new_data)
    print("\nPredictions:", predictions)
else:
    print("\nSkipping new_data prediction: columns do not match raw-dataset.csv features.")
    
