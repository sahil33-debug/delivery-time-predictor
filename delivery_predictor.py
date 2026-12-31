import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_absolute_error, r2_score

# Generate simulated delivery data (reproducible)
np.random.seed(42)
n = 500

distance = np.random.uniform(0.5, 15, n)           # km
prep_time = np.random.uniform(5, 30, n)            # minutes
traffic = np.random.randint(1, 4, n)               # 1 = low, 2 = medium, 3 = high
rain = np.random.randint(0, 2, n)                  # 0 = no, 1 = yes
rush_hour = np.random.randint(0, 2, n)             # 0 = no, 1 = yes

# Delivery time depends on all factors plus some random noise
delivery_time = (
    prep_time
    + distance * 3.5
    + traffic * 4
    + rain * 6
    + rush_hour * 5
    + np.random.normal(0, 3, n)
).round(1)

df = pd.DataFrame({
    'Distance_km': distance.round(1),
    'PrepTime_min': prep_time.round(1),
    'Traffic': traffic,
    'Rain': rain,
    'RushHour': rush_hour,
    'DeliveryTime_min': delivery_time
})

print("=== Food Delivery Dataset (Simulated) ===")
print(f"Total Orders: {len(df)}")
print(f"\nFirst 5 rows:")
print(df.head())
print(f"\nAverage delivery time: {df['DeliveryTime_min'].mean():.1f} minutes")
# Prepare data
features = ['Distance_km', 'PrepTime_min', 'Traffic', 'Rain', 'RushHour']
X = df[features]
y = df['DeliveryTime_min']

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Train Random Forest
model = RandomForestRegressor(n_estimators=100, random_state=42)
model.fit(X_train, y_train)

# Evaluate
y_pred = model.predict(X_test)
mae = mean_absolute_error(y_test, y_pred)
r2 = r2_score(y_test, y_pred)

print("\n=== Model Performance ===")
print(f"R2 Score: {r2:.2f}")
print(f"Mean Absolute Error: {mae:.1f} minutes")

# Which factors matter most?
print("\n=== Feature Importance ===")
importance = pd.Series(model.feature_importances_, index=features).sort_values(ascending=False)
for name, score in importance.items():
    print(f"{name}: {score*100:.1f}%")

# Predict
print("\n=== Delivery Time Predictor ===")
while True:
    inp = input("\nEnter Distance_km, PrepTime_min, Traffic(1-3), Rain(0/1), RushHour(0/1) separated by commas (or 'quit'): ")
    if inp.lower() == 'quit':
        break
    try:
        values = [float(x) for x in inp.split(',')]
        data = pd.DataFrame([values], columns=features)
        pred = model.predict(data)[0]
        print(f"Estimated delivery time: {pred:.0f} minutes")
    except Exception:
        print("Invalid input! Enter 5 numbers separated by commas.")