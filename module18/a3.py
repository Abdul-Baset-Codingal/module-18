# Classification & Regression Activity

import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression, LinearRegression

# Step 1: Sample data
data = {
    "StudyHours": [2, 3, 4, 5, 6, 7, 8, 9, 10],
    "Marks": [35, 40, 45, 50, 55, 65, 70, 80, 85]
}
df = pd.DataFrame(data)

# Step 2: Create labels for classification
# If marks >= 50 → Pass (1), else Fail (0)
df["Pass"] = df["Marks"].apply(lambda x: 1 if x >= 50 else 0)

# Features (X) and outputs (y)
X = df[["StudyHours"]]
y_class = df["Pass"]       # For Classification
y_reg = df["Marks"]        # For Regression

# Step 3: Train Classification Model
clf = LogisticRegression()
clf.fit(X, y_class)

# Step 4: Train Regression Model
reg = LinearRegression()
reg.fit(X, y_reg)

# Step 5: Test both models with a new student who studied 6.5 hours
study_hours = [[6.5]]

# Classification prediction
pred_class = clf.predict(study_hours)[0]
print("🎯 Classification Output (Pass/Fail):", "Pass ✅" if pred_class == 1 else "Fail ❌")

# Regression prediction
pred_reg = reg.predict(study_hours)[0]
print("📊 Regression Output (Predicted Marks):", round(pred_reg, 2))
