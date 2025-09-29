# Understanding Machine Learning - Jarvis Activity

# Step 1: Import the ML library
from sklearn import tree

# Step 2: Prepare the training data
# Features: [weight (grams), texture (0 = smooth, 1 = rough)]
# Labels: 0 = Apple, 1 = Banana
features = [
    [150, 0],  # Apple
    [170, 0],  # Apple
    [140, 1],  # Banana
    [130, 1]   # Banana
]
labels = [0, 0, 1, 1]

# Step 3: Train Jarvis (Decision Tree model)
jarvis = tree.DecisionTreeClassifier()
jarvis = jarvis.fit(features, labels)

# Step 4: Test Jarvis
# Example: A fruit of 160g and smooth texture
prediction = jarvis.predict([[160, 0]])  

# Step 5: Show result
if prediction[0] == 0:
    print("Jarvis thinks: It's an Apple 🍎")
else:
    print("Jarvis thinks: It's a Banana 🍌")
