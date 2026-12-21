#8.Split the dataset

# Drop rows where 'y' is NaN before splitting for stratification
nan_in_y_indices = y[y.isna()].index
X_cleaned = X.drop(nan_in_y_indices)
y_cleaned = y.drop(nan_in_y_indices)

X_train,X_test,y_train,y_test = train_test_split(
    X_cleaned,
    y_cleaned,
    test_size=0.2,
    random_state=42,
    stratify=y_cleaned
  )
#9.Train the complete pipeline
model_pipeline.fit(X_train,y_train)
#10.Make predictions
y_pred = model_pipeline.predict(X_test)
#11.Evaluate the model
accuracy = accuracy_score(y_test,y_pred)
print("\nModel Accuracy:")
print(accuracy)
print("\nClassification Report:")
print(classification_report(y_test,y_pred))
#12.Predict on NEW RAW DATA
#Example new record
#Use the same column names as your original dataset
new_data = pd.DataFrame({
    "Age":[35,50],
    "Salary":[50000,None],
    "Department":["IT","HR"],
    "city":["Hyderabad",None]
})
print("\nNew Raw Data:")
print(new_data)
#The pipeline automatically:
#1.Fills missing values
#2.Scales numerical columns
#3.Encodes categorical columns
#4.Makes preedictions
predictions=model_pipeline.predict(new_data)
print("\nPredicions:")
print(predictions)
