# Gradient Descent Activity (Simple Example)

import numpy as np

# Step 1: Sample data (Study Hours vs Marks)
X = np.array([1, 2, 3, 4, 5], dtype=float)
y = np.array([2, 4, 6, 8, 10], dtype=float)  # Perfect line y=2x

# Step 2: Initialize slope (m) and intercept (b)
m, b = 0.0, 0.0

# Learning rate (step size for updates)
learning_rate = 0.01

# Number of iterations
epochs = 1000

# Step 3: Gradient Descent Function
for _ in range(epochs):
    y_pred = m * X + b
    error = y - y_pred

    # Calculate gradients
    dm = -(2/len(X)) * sum(X * error)
    db = -(2/len(X)) * sum(error)

    # Update m and b
    m = m - learning_rate * dm
    b = b - learning_rate * db

print("✅ Trained values:")
print("Slope (m):", round(m, 2))
print("Intercept (b):", round(b, 2))

# Step 4: Prediction using trained model
hours = 6
predicted_marks = m * hours + b
print(f"📊 Prediction: For {hours} study hours → Marks = {round(predicted_marks, 2)}")
