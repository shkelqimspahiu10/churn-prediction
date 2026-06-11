import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
import joblib

def load_and_prepare(path):
    df = pd.read_csv(path)

    le_contract = LabelEncoder()
    le_payment = LabelEncoder()
    df["contract_type"] = le_contract.fit_transform(df["contract_type"])
    df["payment_method"] = le_payment.fit_transform(df["payment_method"])

    features = ["tenure", "num_products", "monthly_charges", "total_charges",
                "support_calls", "last_login_days", "contract_type", "payment_method"]
    X = df[features]
    y = df["churn"]

    return X, y, features

def train(path):
    X, y, features = load_and_prepare(path)

    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    # Logistic Regression
    lr = LogisticRegression(max_iter=1000)
    lr.fit(X_train_scaled, y_train)
    lr_preds = lr.predict(X_test_scaled)
    lr_acc = accuracy_score(y_test, lr_preds)

    # Random Forest
    rf = RandomForestClassifier(n_estimators=100, random_state=42)
    rf.fit(X_train, y_train)
    rf_preds = rf.predict(X_test)
    rf_acc = accuracy_score(y_test, rf_preds)

    print(f"Logistic Regression Accuracy: {lr_acc:.4f}")
    print(f"Random Forest Accuracy:       {rf_acc:.4f}")
    print("\nRandom Forest Report:")
    print(classification_report(y_test, rf_preds))

    # Save best model
    joblib.dump(rf, "model.pkl")
    joblib.dump(scaler, "scaler.pkl")
    joblib.dump(features, "features.pkl")
    print("Model saved: model.pkl")

    return rf, scaler, features, X_test, y_test, rf_preds

if __name__ == "__main__":
    train("churn_data.csv")