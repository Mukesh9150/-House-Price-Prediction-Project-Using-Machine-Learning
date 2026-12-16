
import pandas as pd
import numpy as np
import joblib
import sklearn

from pathlib import Path

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, r2_score

# Project directory
BASE_DIR = Path(__file__).resolve().parent

# 1. Load dataset
df = pd.read_csv(BASE_DIR / "data.csv")

print("Dataset Shape:", df.shape)
print("Scikit-learn:", sklearn.__version__)

# 2. Data cleaning
df = df[df["price"] > 0].copy()

# 3. Date conversion
df["date"] = pd.to_datetime(
    df["date"],
    errors="coerce"
)

df["sale_year"] = df["date"].dt.year
df["sale_month"] = df["date"].dt.month

df = df.dropna(
    subset=["sale_year", "sale_month"]
)

# 4. Feature engineering
df["house_age"] = (
    df["sale_year"] - df["yr_built"]
)

df["renovated"] = (
    df["yr_renovated"] > 0
).astype(int)

# 5. Features and target
X = df.drop(
    columns=[
        "price",
        "date",
        "street",
        "country",
        "yr_renovated"
    ]
)

y = df["price"]

# 6. Train test split
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)

# 7. Identify numerical and categorical columns
categorical_features = X.select_dtypes(
    include=["object"]
).columns.tolist()

numerical_features = X.select_dtypes(
    include=["number"]
).columns.tolist()

# 8. Preprocessing
preprocessor = ColumnTransformer(
    transformers=[
        (
            "num",
            StandardScaler(),
            numerical_features
        ),
        (
            "cat",
            OneHotEncoder(handle_unknown="ignore"),
            categorical_features
        )
    ]
)

# 9. Build ML pipeline
model = Pipeline(
    steps=[
        ("preprocessor", preprocessor),
        (
            "model",
            RandomForestRegressor(
                n_estimators=100,
                random_state=42,
                n_jobs=-1
            )
        )
    ]
)

# 10. Train model
print("Training model...")

model.fit(X_train, y_train)

# 11. Evaluate model
predictions = model.predict(X_test)

mae = mean_absolute_error(
    y_test,
    predictions
)

r2 = r2_score(
    y_test,
    predictions
)

print("MAE:", mae)
print("R2 Score:", r2)

# 12. Save model
model_path = BASE_DIR / "house_price_model.pkl"

joblib.dump(model, model_path)

print("Model saved successfully!")
print("Model location:", model_path)
