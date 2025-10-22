import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, r2_score
import numpy as np


def train_housing_predictor(csv_path="Housing.csv"):
    """
    Loads housing data, trains a linear regression model,
    and evaluates its performance.
    """
    try:
        data = pd.read_csv(csv_path)

        features = [
            'bedrooms', 'bathrooms', 'sqft_living', 'sqft_lot', 'floors',
            'waterfront', 'view', 'condition', 'grade', 'sqft_above',
            'sqft_basement', 'yr_built', 'yr_renovated', 'lat', 'long',
            'sqft_living15', 'sqft_lot15'
        ]

        target = 'price'

        X = data[features]
        y = data[target]

        X = X.fillna(X.mean())
        y = y.fillna(y.mean())

        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.2, random_state=42
        )

        print("Training a Linear Regression model...")
        model = LinearRegression()
        model.fit(X_train, y_train)
        print("Model training complete.")

        print("\n--- Model Evaluation ---")

        y_pred = model.predict(X_test)

        mae = mean_absolute_error(y_test, y_pred)
        r2 = r2_score(y_test, y_pred)
        mean_price = y.mean()

        print(f"Target Mean Price: ${mean_price:,.2f}")
        print(f"Mean Absolute Error (MAE): ${mae:,.2f}")
        print(f"R-squared (R²): {r2:.4f}")

        print(f"\nInterpretation:")
        print(
            f"The R² value of {r2:.4f} means that our model explains approximately {r2*100:.1f}% of the variance in home prices.")
        print(
            f"The MAE of ${mae:,.2f} means that, on average, our model's price prediction is off by about this amount.")

        print("\n--- Feature Coefficients ---")
        print("(How much a one-unit change in the feature affects the price)")

        coeffs = pd.DataFrame(model.coef_, X.columns, columns=['Coefficient'])
        print(coeffs.sort_values('Coefficient', ascending=False))

    except FileNotFoundError:
        print(f"Error: The file '{csv_path}' was not found.")
    except Exception as e:
        print(f"An error occurred: {e}")


if __name__ == "__main__":
    train_housing_predictor(csv_path="Housing.csv")
