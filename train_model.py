"""
Train and evaluate the Student Performance Prediction model.
Dataset: student_performance.csv (synthetic demonstration dataset).
"""
import pandas as pd
import joblib
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

DATA_FILE = "student_performance.csv"
MODEL_FILE = "student_model.pkl"
FEATURES = [
    "study_hours_per_day",
    "attendance_percent",
    "previous_exam_marks",
    "assignments_completed",
    "sleep_hours",
]

def main():
    data = pd.read_csv(DATA_FILE)
    X, y = data[FEATURES], data["final_marks"]
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, random_state=42
    )
    model = RandomForestRegressor(
        n_estimators=200, max_depth=10, min_samples_split=4,
        random_state=42, n_jobs=-1
    )
    model.fit(X_train, y_train)
    predicted = model.predict(X_test)

    print("STUDENT PERFORMANCE MODEL EVALUATION")
    print("------------------------------------")
    print(f"Training records : {len(X_train)}")
    print(f"Testing records  : {len(X_test)}")
    print(f"MAE              : {mean_absolute_error(y_test, predicted):.2f}")
    print(f"RMSE             : {mean_squared_error(y_test, predicted) ** 0.5:.2f}")
    print(f"R2 score         : {r2_score(y_test, predicted):.3f}")

    joblib.dump(model, MODEL_FILE)
    print(f"Trained model saved to: {MODEL_FILE}")

if __name__ == "__main__":
    main()
