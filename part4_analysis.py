import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
# Load dataset
df = pd.read_csv("students.csv")

print("\n--- First 5 Rows ---")
print(df.head())

print("\n--- Shape ---")
print(df.shape)

print("\n--- Data Types ---")
print(df.dtypes)

print("\n--- Summary Statistics ---")
print(df.describe())

print("\n--- Pass / Fail Count ---")
print(df["passed"].value_counts())

# Subject columns
subject_cols = ["math", "science", "english", "history", "pe"]

print("\n--- Average (Passed Students) ---")
print(df[df["passed"] == 1][subject_cols].mean())

print("\n--- Average (Failed Students) ---")
print(df[df["passed"] == 0][subject_cols].mean())

# Highest average student
df["average"] = df[subject_cols].mean(axis=1)

top_student = df.loc[df["average"].idxmax()]

print("\n--- Top Student ---")
print(top_student["name"], "| Average:", top_student["average"])
# Add avg_score column
subject_cols = ["math", "science", "english", "history", "pe"]
df["avg_score"] = df[subject_cols].mean(axis=1)

print("\n--- Bar Chart ---")

avg_scores = df[subject_cols].mean()

plt.figure()
avg_scores.plot(kind="bar")

plt.title("Average Score per Subject")
plt.xlabel("Subjects")
plt.ylabel("Average Score")

plt.savefig("plot1_bar.png")
plt.show()

print("\n--- Histogram ---")

plt.figure()

plt.hist(df["math"], bins=5)

mean_math = df["math"].mean()
plt.axvline(mean_math, linestyle="dashed")

plt.title("Math Score Distribution")
plt.xlabel("Math Score")
plt.ylabel("Frequency")

plt.savefig("plot2_hist.png")
plt.show()

print("\n--- Scatter Plot ---")

plt.figure()

# Passed students
passed = df[df["passed"] == 1]
plt.scatter(passed["study_hours_per_day"], passed["avg_score"], label="Pass")

# Failed students
failed = df[df["passed"] == 0]
plt.scatter(failed["study_hours_per_day"], failed["avg_score"], label="Fail")

plt.title("Study Hours vs Avg Score")
plt.xlabel("Study Hours per Day")
plt.ylabel("Average Score")

plt.legend()

plt.savefig("plot3_scatter.png")
plt.show()

print("\n--- Seaborn Bar Plots ---")

plt.figure(figsize=(10, 4))

# Math
plt.subplot(1, 2, 1)
sns.barplot(data=df, x="passed", y="math")
plt.title("Math Score (Pass vs Fail)")

# Science
plt.subplot(1, 2, 2)
sns.barplot(data=df, x="passed", y="science")
plt.title("Science Score (Pass vs Fail)")

plt.savefig("plot4_seaborn_bar.png")
plt.show()

print("\n--- Seaborn Scatter Plot ---")

plt.figure()

# Pass
sns.regplot(
    data=df[df["passed"] == 1],
    x="attendance_pct",
    y="avg_score",
    label="Pass"
)

# Fail
sns.regplot(
    data=df[df["passed"] == 0],
    x="attendance_pct",
    y="avg_score",
    label="Fail"
)

plt.title("Attendance vs Avg Score")
plt.xlabel("Attendance %")
plt.ylabel("Average Score")

plt.legend()

plt.savefig("plot5_seaborn_scatter.png")
plt.show()
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
import matplotlib.pyplot as plt
import numpy as np

print("\n--- Machine Learning Model ---")

# Step 1: Prepare Data
X = df[['math', 'science', 'english', 'history', 'pe', 'attendance_pct', 'study_hours_per_day']]
y = df['passed']

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Scaling
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# Step 2: Train Model
model = LogisticRegression()
model.fit(X_train_scaled, y_train)

print("Training Accuracy:", model.score(X_train_scaled, y_train))

# Step 3: Evaluate
y_pred = model.predict(X_test_scaled)

print("Test Accuracy:", model.score(X_test_scaled, y_test))

print("\n--- Predictions ---")
for i in range(len(X_test)):
    name = df.loc[X_test.index[i], 'name']
    actual = y_test.iloc[i]
    predicted = y_pred[i]
    result = "Correct" if actual == predicted else "Wrong"
    print(f"{name} | Actual: {actual} | Predicted: {predicted} → {result}")

# Step 4: Feature Importance
coefficients = model.coef_[0]
features = X.columns

# Sort by absolute value
sorted_indices = np.argsort(np.abs(coefficients))[::-1]

print("\n--- Feature Importance ---")
for i in sorted_indices:
    print(f"{features[i]}: {coefficients[i]:.4f}")

# Plot
colors = ['green' if coef > 0 else 'red' for coef in coefficients]

plt.figure()
plt.barh(features, coefficients)
plt.title("Feature Importance")
plt.xlabel("Coefficient Value")
plt.ylabel("Features")
plt.savefig("feature_importance.png")
plt.show()

# Step 5: Predict New Student
new_student = [[75, 70, 68, 65, 80, 82, 3.2]]

new_student_scaled = scaler.transform(new_student)
prediction = model.predict(new_student_scaled)
probability = model.predict_proba(new_student_scaled)

print("\n--- New Student Prediction ---")
print("Prediction:", "Pass" if prediction[0] == 1 else "Fail")
print("Probability:", probability)