import os
import shutil
import json

# Define paths
base_dir = "Eksperimen_SML_Ariel-Hebron-Simanjuntak"
raw_dir = os.path.join(base_dir, "credit_risk_dataset_raw")
prep_dir = os.path.join(base_dir, "preprocessing")
prep_data_dir = os.path.join(prep_dir, "credit_risk_dataset_preprocessing")
workflow_dir = os.path.join(base_dir, ".github", "workflows")

# Create directories
os.makedirs(raw_dir, exist_ok=True)
os.makedirs(prep_dir, exist_ok=True)
os.makedirs(prep_data_dir, exist_ok=True)
os.makedirs(workflow_dir, exist_ok=True)

# Also create `.workflow` for literal adherence just in case, though it will do nothing in Github Actions
os.makedirs(os.path.join(base_dir, ".workflow"), exist_ok=True)

# Copy the raw dataset
if os.path.exists("credit_risk_dataset.csv"):
    shutil.copy("credit_risk_dataset.csv", os.path.join(raw_dir, "credit_risk_dataset.csv"))

# --- Create IPYNB Notebook ---
nb = {
    "cells": [
        {
            "cell_type": "markdown",
            "metadata": {},
            "source": [
                "# **1. Perkenalan Dataset**\n",
                "Tahap pertama, Anda harus mencari dan menggunakan dataset dengan ketentuan sebagai berikut:\n",
                "\n",
                "1. **Sumber Dataset**:  \n",
                "   Dataset dapat diperoleh dari berbagai sumber, seperti public repositories (*Kaggle*, *UCI ML Repository*, *Open Data*) atau data primer yang Anda kumpulkan sendiri."
            ]
        },
        {
            "cell_type": "markdown",
            "metadata": {},
            "source": [
                "# **2. Import Library**\n",
                "Pada tahap ini, Anda perlu mengimpor beberapa pustaka (library) Python yang dibutuhkan untuk analisis data dan pembangunan model machine learning atau deep learning."
            ]
        },
        {
            "cell_type": "code",
            "execution_count": None,
            "metadata": {},
            "outputs": [],
            "source": [
                "import pandas as pd\n",
                "import numpy as np\n",
                "import matplotlib.pyplot as plt\n",
                "import seaborn as sns\n",
                "import os\n",
                "from sklearn.model_selection import train_test_split\n",
                "from sklearn.preprocessing import StandardScaler, OneHotEncoder\n",
                "from sklearn.impute import SimpleImputer\n",
                "from sklearn.pipeline import Pipeline\n",
                "from sklearn.compose import ColumnTransformer"
            ]
        },
        {
            "cell_type": "markdown",
            "metadata": {},
            "source": [
                "# **3. Memuat Dataset**\n",
                "Pada tahap ini, Anda perlu memuat dataset ke dalam notebook. Jika dataset dalam format CSV, Anda bisa menggunakan pustaka pandas untuk membacanya."
            ]
        },
        {
            "cell_type": "code",
            "execution_count": None,
            "metadata": {},
            "outputs": [],
            "source": [
                "data_path = '../credit_risk_dataset_raw/credit_risk_dataset.csv'\n",
                "data = pd.read_csv(data_path)\n",
                "display(data.head())"
            ]
        },
        {
            "cell_type": "markdown",
            "metadata": {},
            "source": [
                "# **4. Exploratory Data Analysis (EDA)**\n",
                "Pada tahap ini, Anda akan melakukan **Exploratory Data Analysis (EDA)** untuk memahami karakteristik dataset."
            ]
        },
        {
            "cell_type": "code",
            "execution_count": None,
            "metadata": {},
            "outputs": [],
            "source": [
                "print(data.info())\n",
                "print(data.describe())\n",
                "\n",
                "# Memeriksa missing values\n",
                "print('\\nMissing values:')\n",
                "print(data.isnull().sum())\n",
                "\n",
                "# Plot target distribution\n",
                "plt.figure(figsize=(6, 4))\n",
                "sns.countplot(data=data, x='loan_status')\n",
                "plt.title('Distribusi Loan Status (Target)')\n",
                "plt.show()"
            ]
        },
        {
            "cell_type": "markdown",
            "metadata": {},
            "source": [
                "# **5. Data Preprocessing**\n",
                "Pada tahap ini, data preprocessing adalah langkah penting untuk memastikan kualitas data sebelum digunakan dalam model machine learning..."
            ]
        },
        {
            "cell_type": "code",
            "execution_count": None,
            "metadata": {},
            "outputs": [],
            "source": [
                "# Pisahkan fitur dan target\n",
                "X = data.drop(columns=['loan_status'])\n",
                "y = data['loan_status']\n",
                "\n",
                "# Tentukan kolom numerik dan kategorikal\n",
                "numeric_features = X.select_dtypes(include=['int64', 'float64']).columns\n",
                "categorical_features = X.select_dtypes(include=['object']).columns\n",
                "\n",
                "# Buat pipeline preprocessing\n",
                "numeric_transformer = Pipeline(steps=[\n",
                "    ('imputer', SimpleImputer(strategy='median')),\n",
                "    ('scaler', StandardScaler())\n",
                "])\n",
                "\n",
                "categorical_transformer = Pipeline(steps=[\n",
                "    ('imputer', SimpleImputer(strategy='most_frequent')),\n",
                "    ('onehot', OneHotEncoder(handle_unknown='ignore', sparse_output=False))\n",
                "])\n",
                "\n",
                "preprocessor = ColumnTransformer(\n",
                "    transformers=[\n",
                "        ('num', numeric_transformer, numeric_features),\n",
                "        ('cat', categorical_transformer, categorical_features)\n",
                "    ])\n",
                "\n",
                "# Fit dan transform data\n",
                "X_preprocessed = preprocessor.fit_transform(X)\n",
                "\n",
                "# Menyatukan kembali ke dalam DataFrame\n",
                "cat_feature_names = preprocessor.named_transformers_['cat']['onehot'].get_feature_names_out(categorical_features)\n",
                "all_feature_names = list(numeric_features) + list(cat_feature_names)\n",
                "\n",
                "X_prep_df = pd.DataFrame(X_preprocessed, columns=all_feature_names)\n",
                "df_final = pd.concat([X_prep_df, y.reset_index(drop=True)], axis=1)\n",
                "\n",
                "# Simpan data yang sudah diproses\n",
                "output_dir = 'credit_risk_dataset_preprocessing'\n",
                "os.makedirs(output_dir, exist_ok=True)\n",
                "df_final.to_csv(os.path.join(output_dir, 'credit_risk_dataset_processed.csv'), index=False)\n",
                "print('Data preprocessing selesai dan disimpan.')"
            ]
        }
    ],
    "metadata": {
        "kernelspec": {
            "display_name": "Python 3",
            "language": "python",
            "name": "python3"
        },
        "language_info": {
            "codemirror_mode": {
                "name": "ipython",
                "version": 3
            },
            "file_extension": ".py",
            "mimetype": "text/x-python",
            "name": "python",
            "nbconvert_exporter": "python",
            "pygments_lexer": "ipython3",
            "version": "3.10.12"
        }
    },
    "nbformat": 4,
    "nbformat_minor": 4
}

with open(os.path.join(prep_dir, "Eksperimen_Ariel-Hebron-Simanjuntak.ipynb"), "w") as f:
    json.dump(nb, f)

# --- Create automate script ---
automate_code = """import pandas as pd
import os
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer

def run_preprocessing(input_path, output_dir):
    print(f"Loading data from {input_path}")
    data = pd.read_csv(input_path)
    
    # Menghapus duplikat misal ada
    data = data.drop_duplicates()
    
    X = data.drop(columns=['loan_status'])
    y = data['loan_status']
    
    numeric_features = X.select_dtypes(include=['int64', 'float64']).columns
    categorical_features = X.select_dtypes(include=['object']).columns
    
    numeric_transformer = Pipeline(steps=[
        ('imputer', SimpleImputer(strategy='median')),
        ('scaler', StandardScaler())
    ])
    
    categorical_transformer = Pipeline(steps=[
        ('imputer', SimpleImputer(strategy='most_frequent')),
        ('onehot', OneHotEncoder(handle_unknown='ignore', sparse_output=False))
    ])
    
    preprocessor = ColumnTransformer(
        transformers=[
            ('num', numeric_transformer, numeric_features),
            ('cat', categorical_transformer, categorical_features)
        ])
    
    print("Preprocessing data...")
    X_preprocessed = preprocessor.fit_transform(X)
    
    cat_feature_names = preprocessor.named_transformers_['cat']['onehot'].get_feature_names_out(categorical_features)
    all_feature_names = list(numeric_features) + list(cat_feature_names)
    
    X_prep_df = pd.DataFrame(X_preprocessed, columns=all_feature_names)
    df_final = pd.concat([X_prep_df, y.reset_index(drop=True)], axis=1)
    
    os.makedirs(output_dir, exist_ok=True)
    output_path = os.path.join(output_dir, 'credit_risk_dataset_processed.csv')
    df_final.to_csv(output_path, index=False)
    print(f"Data saved to {output_path}")

if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument('--input', type=str, default='../credit_risk_dataset_raw/credit_risk_dataset.csv')
    parser.add_argument('--output_dir', type=str, default='./credit_risk_dataset_preprocessing')
    args = parser.parse_args()
    
    run_preprocessing(args.input, args.output_dir)
"""
with open(os.path.join(prep_dir, "automate_Ariel-Hebron-Simanjuntak.py"), "w") as f:
    f.write(automate_code)

# --- Create GitHub Action Workflow ---
workflow_code = """name: Data Preprocessing Pipeline

on:
  push:
    paths:
      - 'credit_risk_dataset_raw/**'
      - 'preprocessing/automate_Ariel-Hebron-Simanjuntak.py'
      - '.github/workflows/preprocessing.yml'
  workflow_dispatch:

jobs:
  preprocess:
    runs-on: ubuntu-latest

    defaults:
      run:
        working-directory: preprocessing

    steps:
    - name: Checkout Repository
      uses: actions/checkout@v3

    - name: Set up Python
      uses: actions/setup-python@v4
      with:
        python-version: '3.12.7'

    - name: Install Dependencies
      run: |
        python -m pip install --upgrade pip
        pip install pandas numpy scikit-learn

    - name: Run Automation Script
      run: |
        python automate_Ariel-Hebron-Simanjuntak.py --input ../credit_risk_dataset_raw/credit_risk_dataset.csv --output_dir ./credit_risk_dataset_preprocessing
    
    - name: Verify Output
      run: |
        ls -l credit_risk_dataset_preprocessing/
        
    - name: Commit Processed Data
      run: |
        git config --global user.name 'github-actions[bot]'
        git config --global user.email 'github-actions[bot]@users.noreply.github.com'
        git add credit_risk_dataset_preprocessing/
        git commit -m "Update processed dataset via GitHub Actions" || echo "No changes to commit"
        git push
"""
with open(os.path.join(workflow_dir, "preprocessing.yml"), "w") as f:
    f.write(workflow_code)

print("Setup completed successfully.")
