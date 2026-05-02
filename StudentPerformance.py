import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.linear_model import LinearRegression
import numpy as np

# ----------------------------
# 1. Create Dataset
# ----------------------------
data = {
    "Name": ["A", "B", "C", "D", "E"],
    "Math": [85, 70, 90, 60, 75],
    "Science": [80, 65, 88, 70, 72],
    "English": [78, 60, 92, 68, 74],
    "Attendance": [90, 75, 95, 70, 85],
    "StudyHours": [3, 2, 4, 1.5, 2.5]
}

df = pd.DataFrame(data)

# ----------------------------
# 2. Feature Engineering
# ----------------------------
df["Average"] = (df["Math"] + df["Science"] + df["English"]) / 3

# Performance Category
def performance(avg):
    if avg >= 85:
        return "Excellent"
    elif avg >= 70:
        return "Good"
    else:
        return "Needs Improvement"

df["Performance"] = df["Average"].apply(performance)

# ----------------------------
# 3. Descriptive Analytics
# ----------------------------
print("===== Complete Dataset =====")
print(df)

print("\n===== Statistical Summary =====")
print(df.describe())

# ----------------------------
# 4. Correlation Analysis
# ----------------------------
print("\n===== Correlation Matrix =====")
print(df.corr(numeric_only=True))

plt.figure()
sns.heatmap(df.corr(numeric_only=True), annot=True)
plt.title("Correlation Heatmap")
plt.show()

# ----------------------------
# 5. Attendance vs Performance
# ----------------------------
plt.figure()
sns.scatterplot(x="Attendance", y="Average", data=df)
plt.title("Attendance vs Average Marks")
plt.show()

# ----------------------------
# 6. Study Hours vs Average
# ----------------------------
plt.figure()
sns.regplot(x="StudyHours", y="Average", data=df)
plt.title("Study Hours vs Average Marks")
plt.show()

# ----------------------------
# 7. Predictive Analytics (Linear Regression)
# ----------------------------
X = df[["StudyHours"]]
y = df["Average"]

model = LinearRegression()
model.fit(X, y)

# Predict average for 5 study hours
predicted = model.predict([[5]])
print("\nPredicted Average if Study Hours = 5:", predicted[0])
