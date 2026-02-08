import os
import pandas as pd
import numpy as np
import joblib
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import r2_score

# Ensure model directory exists
os.makedirs("model", exist_ok=True)

# Load data
df = pd.read_csv("data/Airbnb_open_data_processed.csv")

# Normalize columns (already verified)
df.columns = df.columns.str.strip().str.lower().str.replace(" ", "_")

# Drop rows with missing values in used columns
features = [
    "lat",
    "long",
    "availability_365",
    "reviews_per_month",
    "minimum_nights",
    "service_fee",
    "review_rate_number",
    "calculated_host_listings_count"
]

df = df.dropna(subset=features + ["price"])

X = df[features]
y = np.log1p(df["price"])  # log transform for stability

# Train-test split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# Train model
model = RandomForestRegressor(
    n_estimators=400,
    max_depth=18,
    random_state=42,
    n_jobs=-1
)
model.fit(X_train, y_train)

# Evaluate
preds = model.predict(X_test)
r2 = r2_score(y_test, preds)
print("R2 Score:", round(r2, 3))

# Save model
joblib.dump(model, "model/price_model.pkl")
print("✅ Model saved at model/price_model.pkl")
