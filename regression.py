import pandas as pd
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error, r2_score

# Load dataset without headers
df = pd.read_csv(
    "4) house Prediction Data Set.csv",
    sep=r"\s+",
    header=None
)

# Add proper column names
df.columns = [
    'crim', 'zn', 'indus', 'chas', 'nox',
    'rm', 'age', 'dis', 'rad', 'tax',
    'ptratio', 'b', 'lstat', 'medv'
]

print("Dataset Loaded Successfully")

# Show first 5 rows
print(df.head())

# Select feature and target
X = df[['rm']]
y = df['medv']

# Split dataset
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# Create model
model = LinearRegression()

# Train model
model.fit(X_train, y_train)

# Predict
y_pred = model.predict(X_test)

# Evaluation
mse = mean_squared_error(y_test, y_pred)
r2 = r2_score(y_test, y_pred)

print("\nModel Evaluation")
print("Mean Squared Error:", mse)
print("R2 Score:", r2)

# Plot graph
plt.figure(figsize=(8,5))

plt.scatter(
    X_test,
    y_test,
    color='blue',
    label='Actual Prices'
)

plt.plot(
    X_test,
    y_pred,
    color='red',
    linewidth=2,
    label='Regression Line'
)

plt.title("House Price Prediction")
plt.xlabel("Average Number of Rooms (rm)")
plt.ylabel("House Price (medv)")

plt.legend()

plt.savefig("regression_plot.png")

plt.show()

print("REGRESSION ANALYSIS COMPLETED!")