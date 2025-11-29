import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, confusion_matrix
import matplotlib.pyplot as plt
import seaborn as sns

# Generate synthetic supply chain data
np.random.seed(42)
n_samples = 1000

data = {
    'Lead_Time': np.random.randint(1, 30, n_samples),
    'Order_Quantity': np.random.randint(10, 100, n_samples),
    'Transportation_Cost': np.random.randint(50, 500, n_samples),
    'Warehouse_Capacity_Usage': np.random.rand(n_samples) * 100,
    'Supplier_Reliability': np.random.rand(n_samples),
    'Demand_Fluctuation': np.random.rand(n_samples),
    'Bottleneck': np.random.choice([0, 1], n_samples, p=[0.8, 0.2])  # 0: No Bottleneck, 1: Bottleneck
}

df = pd.DataFrame(data)

# Feature Engineering (example)
df['Total_Cost'] = df['Transportation_Cost'] + (df['Order_Quantity'] * 2) # Simple cost calculation

# Define features (X) and target (y)
X = df[['Lead_Time', 'Order_Quantity', 'Transportation_Cost', 'Warehouse_Capacity_Usage', 'Supplier_Reliability', 'Demand_Fluctuation', 'Total_Cost']]
y = df['Bottleneck']

# Split data into training and testing sets
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=42)

# Train a RandomForestClassifier model
model = RandomForestClassifier(n_estimators=100, random_state=42)
model.fit(X_train, y_train)

# Make predictions on the test set
y_pred = model.predict(X_test)

# Evaluate the model
print("Classification Report:\n", classification_report(y_test, y_pred))
print("Confusion Matrix:\n", confusion_matrix(y_test, y_pred))

# Feature Importance Visualization
feature_importances = model.feature_importances_
feature_names = X.columns

plt.figure(figsize=(10, 6))
sns.barplot(x=feature_importances, y=feature_names)
plt.title("Feature Importances")
plt.xlabel("Importance")
plt.ylabel("Feature")
plt.show()

# Example: Predict bottleneck probability for new data
new_data = pd.DataFrame({
    'Lead_Time': [15],
    'Order_Quantity': [60],
    'Transportation_Cost': [300],
    'Warehouse_Capacity_Usage': [75],
    'Supplier_Reliability': [0.6],
    'Demand_Fluctuation': [0.7],
    'Total_Cost': [420]
})

bottleneck_probability = model.predict_proba(new_data)[:, 1]
print(f"Predicted Bottleneck Probability for new data: {bottleneck_probability[0]:.4f}")