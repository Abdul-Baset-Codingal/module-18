# Regression Analysis Activity

import pandas as pd
import matplotlib.pyplot as plt
from sklearn.linear_model import LinearRegression

# Step 1: Sample dataset (Study Hours vs Marks)
data = {
    "StudyHours": [1, 2, 3, 4, 5, 6, 7, 8, 9],
    "Marks": [20, 30, 35, 50, 55, 65, 70, 85, 90]
}
df = pd.DataFrame(data)

# Step 2: Prepare input and output
X = df[["StudyHours"]]   # Independent variable
y = df["Marks"]          # Dependent variable

# Step 3: Train Linear Regression Model
model = LinearRegression()
model.fit(X, y)

# Step 4: Predict marks for a student who studied 7.5 hours
predicted_marks = model.predict([[7.5]])
print("📊 Predicted Marks for 7.5 hours of study:", round(predicted_marks[0], 2))

# Step 5: Visualize Regression Line
plt.scatter(X, y, color="blue", label="Actual Data")
plt.plot(X, model.predict(X), color="red", label="Regression Line")
plt.xlabel("Study Hours")
plt.ylabel("Marks")
plt.title("Regression Analysis: Study Hours vs Marks")
plt.legend()
plt.show()
