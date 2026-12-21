# Load dataset and define X and y
df = pd.read_csv("raw-dataset.csv")
X = df.drop(columns=["Target"])
y = df["Target"]

# Identify numerical and categorical columns
numerical_features = X.select_dtypes(include=["int64","float64"]).columns
categorical_features = X.select_dtypes(include=["object","category","bool"]).columns
print("\nNumerical Features:")
print(list(numerical_features))
print("\nCategorical Features:")
print(list(categorical_features))
#4.Numerical preprocessing pipeline
numerical_pipeline = Pipeline(
    steps=[
      #Fill missing numerical values with median
        ("imputer", SimpleImputer(strategy="median")),

      #Standardize numerical features
        ("scaler", StandardScaler())
    ]
)
#5.Categorical preprocessing pipeline
categorical_pipeline = Pipeline(
    steps=[
        #Fill missing categorical values with most frequent value
        ("imputer",SimpleImputer(strategy="most_frequent")),
        #convert categorical values into numerical values
        ("encoder",OneHotEncoder(handle_unknown="ignore",sparse_output=False))
    ]
)
#6.Combine numerical and categorical pipelines
preprocessor = ColumnTransformer(
    transformers=[
      ("numerical",numerical_pipeline,numerical_features),
      ("categorical",categorical_pipeline,categorical_features)
    ]
)
#7.Create complete Machine Learning pipeline
model_pipeline = Pipeline(
    steps=[
        ("preprocessor",preprocessor),
        #Machine Learning model
        ("model", RandomForestClassifier(
            n_estimators=100,
            random_state=42
            ))
           ]
)
