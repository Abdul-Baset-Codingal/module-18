# Multiple Linear Regression Activity

import pandas as pd
from sklearn.linear_model import LinearRegression

# Step 1: Sample dataset
data = {
    "StudyHours": [2, 3, 4, 5, 6, 7, 8],
    "SleepHours": [9, 8, 8, 7, 7, 6, 6],
    "Marks": [50, 55, 60, 65, 70, 75, 80]
}

df = pd.DataFrame(data)

# Step 2: Independent variables (X) and target (y)
X = df[["StudyHours", "SleepHours"]]   # Multiple features
y = df["Marks"]

# Step 3: Train the model
model = LinearRegression()
model.fit(X, y)

# Step 4: Predict marks for a student
# Example: 6 hours study, 7 hours sleep
prediction = model.predict([[6, 7]])

print("📊 Predicted Marks:", round(prediction[0], 2))

# Step 5: Show coefficients (importance of each feature)
print("⚖️ Coefficients (weights):", model.coef_)
print("🎯 Intercept:", model.intercept_)
