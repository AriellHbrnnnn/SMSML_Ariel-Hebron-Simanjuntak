import pandas as pd
import mlflow
import mlflow.sklearn
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score

if __name__ == "__main__":
    # Local tracking (default)
    mlflow.set_tracking_uri("http://127.0.0.1:5000") # As per kriteria requirement "alamat localhost"
    mlflow.set_experiment("Credit Risk - Basic")

    # Load data
    data_path = "namadataset_preprocessing/credit_risk_processed.csv"
    df = pd.read_csv(data_path)
    
    X = df.drop(columns=['loan_status'])
    y = df['loan_status']
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

    # Autologging Basic
    mlflow.sklearn.autolog()

    with mlflow.start_run(run_name="RandomForest_Basic"):
        model = RandomForestClassifier(n_estimators=100, random_state=42)
        model.fit(X_train, y_train)
        
        y_pred = model.predict(X_test)
        acc = accuracy_score(y_test, y_pred)
        print(f"Basic Model Accuracy: {acc}")
