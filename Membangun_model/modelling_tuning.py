import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import mlflow
import mlflow.sklearn
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix
import dagshub
import os

def plot_confusion_matrix(y_true, y_pred, run_name):
    cm = confusion_matrix(y_true, y_pred)
    plt.figure(figsize=(8, 6))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues')
    plt.title(f'Confusion Matrix - {run_name}')
    plt.ylabel('Actual')
    plt.xlabel('Predicted')
    path = "confusion_matrix.png"
    plt.savefig(path)
    plt.close()
    return path

def plot_feature_importance(model, feature_names):
    importances = model.feature_importances_
    indices = np.argsort(importances)[::-1]
    
    plt.figure(figsize=(12, 8))
    plt.title("Feature Importances")
    plt.bar(range(len(importances)), importances[indices], align="center")
    plt.xticks(range(len(importances)), [feature_names[i] for i in indices], rotation=90)
    plt.tight_layout()
    path = "feature_importance.png"
    plt.savefig(path)
    plt.close()
    return path

if __name__ == "__main__":
    # --- Advance: DagsHub Tracking ---
    dagshub.init(repo_owner='AriellHbrnnnn', repo_name='membangun-sistem-machine-learning', mlflow=True)
    mlflow.set_experiment("Credit Risk - Tuning & Manual Logging")

    # Load data
    data_path = "namadataset_preprocessing/credit_risk_processed.csv"
    df = pd.read_csv(data_path)
    
    X = df.drop(columns=['loan_status'])
    y = df['loan_status']
    feature_names = X.columns.tolist()
    
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

    # --- Skilled: Hyperparameter Tuning ---
    param_grid = {
        'n_estimators': [50, 100],
        'max_depth': [None, 10],
        'min_samples_split': [2, 5]
    }
    
    rf = RandomForestClassifier(random_state=42)
    grid_search = GridSearchCV(estimator=rf, param_grid=param_grid, cv=3, n_jobs=-1, verbose=2)
    
    print("Starting Hyperparameter Tuning...")
    grid_search.fit(X_train, y_train)
    best_model = grid_search.best_estimator_

    # --- Advance: Manual Logging ---
    with mlflow.start_run(run_name="RandomForest_Tuning_Advance"):
        # Log Params
        mlflow.log_params(grid_search.best_params_)
        mlflow.log_param("model_type", "RandomForest")
        
        # Log Metrics
        y_pred = best_model.predict(X_test)
        acc = accuracy_score(y_test, y_pred)
        prec = precision_score(y_test, y_pred)
        rec = recall_score(y_test, y_pred)
        f1 = f1_score(y_test, y_pred)
        
        mlflow.log_metric("accuracy", acc)
        mlflow.log_metric("precision", prec)
        mlflow.log_metric("recall", rec)
        mlflow.log_metric("f1_score", f1)
        
        print(f"Metrics - Acc: {acc:.4f}, Prec: {prec:.4f}, Rec: {rec:.4f}, F1: {f1:.4f}")

        # --- Advance: Additional Artifacts ---
        cm_path = plot_confusion_matrix(y_test, y_pred, "Tuning_Advance")
        fi_path = plot_feature_importance(best_model, feature_names)
        
        mlflow.log_artifact(cm_path)
        mlflow.log_artifact(fi_path)
        
        # Log Model
        mlflow.sklearn.log_model(best_model, "model")
        
        print(f"Run completed. Check DagsHub for artifacts: {cm_path}, {fi_path}")
        
    # Cleanup local plot files
    if os.path.exists(cm_path): os.remove(cm_path)
    if os.path.exists(fi_path): os.remove(fi_path)
