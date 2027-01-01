import joblib
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.model_selection import train_test_split

df = pd.read_csv("data/california_housing_new.csv")
x, y = df.drop(columns=["MedHouseVal"]), df["MedHouseVal"]
x_train, _, y_train, _ = train_test_split(x, y, test_size=0.2, random_state=42)

model = HistGradientBoostingRegressor(
    l2_regularization=0.1, learning_rate=0.1, max_depth=None,
    max_leaf_nodes=63, min_samples_leaf=20, random_state=42,
)
model.fit(x_train, y_train)
joblib.dump(model, "model.joblib")
print("model.joblib saved")