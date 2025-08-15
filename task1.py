# Import Libraries
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

# Step 1: Load Dataset

data = pd.read_csv("student_scores.csv")

# Step 2: Explore Dataset
print(data.head())
print(data.info())

# Step 3: Visualize Data
plt.scatter(data['Hours'], data['Scores'], color='blue')
plt.title('Study Hours vs Scores')
plt.xlabel('Hours Studied')
plt.ylabel('Score')
plt.show()

# Step 4: Split Data into Features (X) and Target (y)
X = data[['Hours']]  # Independent variable
y = data['Scores']   # Dependent variable

# Step 5: Split into Training & Test Sets
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Step 6: Train Linear Regression Model
model = LinearRegression()
model.fit(X_train, y_train)

# Step 7: Predict on Test Data
y_pred = model.predict(X_test)

# Step 8: Evaluate Model
print("Mean Absolute Error:", mean_absolute_error(y_test, y_pred))
print("Mean Squared Error:", mean_squared_error(y_test, y_pred))
print("R2 Score:", r2_score(y_test, y_pred))

# Step 9: Visualize Actual vs Predicted
plt.scatter(X_test, y_test, color='blue', label='Actual')
plt.plot(X_test, y_pred, color='red', linewidth=2, label='Predicted')
plt.title('Actual vs Predicted Scores')
plt.xlabel('Hours Studied')
plt.ylabel('Score')
plt.legend()
plt.show()

# Bonus: Predicting Score for a Student Studying 5 Hours
hours = 5
predicted_score = model.predict([[hours]])
print(f"Predicted Score if a student studies {hours} hours: {predicted_score[0]:.2f}")