# Data Preprocessing Activity

import pandas as pd
from sklearn.preprocessing import MinMaxScaler

# Step 1: Create sample data (raw & messy)
data = {
    "Name": [" Alice ", "Bob", "Charlie", " David", None],
    "Math": [80, None, 95, 67, 100],
    "Science": [88, 92, None, 70, 85],
}

df = pd.DataFrame(data)
print("🎯 Raw Data:\n", df, "\n")

# Step 2: Handle missing values (fill with average)
df["Math"].fillna(df["Math"].mean(), inplace=True)
df["Science"].fillna(df["Science"].mean(), inplace=True)

# Step 3: Clean text (remove extra spaces & missing names)
df["Name"] = df["Name"].str.strip()
df.dropna(subset=["Name"], inplace=True)

# Step 4: Scale marks between 0 and 1
scaler = MinMaxScaler()
df[["Math", "Science"]] = scaler.fit_transform(df[["Math", "Science"]])

print("✅ Cleaned & Preprocessed Data:\n", df)
