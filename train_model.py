import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import r2_score, mean_absolute_error, mean_squared_error
import numpy as np
import pickle
import os
import sys

# 💡 ABSOLUTE PATHS CONFIGURATION
CSV_FILE_PATH = r"F:\Car_price\CarPrice_Assignment.csv"
PKL_FILE_PATH = r"F:\Car_price\model.pkl"

try:
    print("Script started...")
    print(f"Checking for CSV file at: {CSV_FILE_PATH}") 

    # 1) Load Data
    if not os.path.exists(CSV_FILE_PATH):
        print(f"ERROR: CSV file not found at: {CSV_FILE_PATH}")
        sys.exit(1)
    
    df = pd.read_csv(CSV_FILE_PATH)
    print(f"Data loaded successfully. Rows: {len(df)}")

    # 2) Preprocess Data (One-Hot Encoding)
    
    # 💡 2.1: استخراج اسم الشركة المصنعة (Maker)
    df['Maker'] = df['CarName'].apply(lambda x: x.split(' ')[0])
    
    # تنظيف بعض الأخطاء الإملائية/الاختصارات الشائعة
    df['Maker'].replace({'porsche': 'porsche', 'porcshce': 'porsche', 
                         'vokswagen': 'volkswagen', 'vw': 'volkswagen',
                         'toyouta': 'toyota', 'subaru': 'subaru', 'maxda': 'mazda',
                         'mercedes': 'mercedes-benz', 'mercedes-benz': 'mercedes-benz',
                         'bmw': 'bmw', 'Nissan': 'nissan', 'audi': 'audi', 
                         'chevrolet': 'chevrolet', 'isuzu': 'isuzu', 'jaguar': 'jaguar', 
                         'honda': 'honda', 'mitsubishi': 'mitsubishi', 'peugeot': 'peugeot',
                         'plymouth': 'plymouth', 'saab': 'saab', 'dodge': 'dodge',
                         'volvo': 'volvo', 'buick': 'buick', 'renault': 'renault'}, inplace=True)
    
    # حذف الأعمدة الأصلية: car_ID و CarName
    df = df.drop(['car_ID', 'CarName'], axis=1)

    # 💡 2.2: تطبيق One-Hot Encoding على الأعمدة النصية
    # الأهم: drop_first=False لضمان وجود عمود لكل شركة مصنعة
    categorical_cols = df.select_dtypes(include=['object']).columns
    df = pd.get_dummies(df, columns=categorical_cols, drop_first=False) 
    print("✔️ One-Hot Encoding applied (All Maker columns retained).")

    # 3) Split Data
    X = df.drop("price", axis=1)
    y = df["price"]
    training_columns = X.columns.tolist() 
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    print(f"Data split done. Training rows: {len(X_train)}")

    # 4) Train Model
    print("Training RandomForestRegressor model...")
    model = RandomForestRegressor(n_estimators=300, random_state=42)
    model.fit(X_train, y_train)
    print("Model trained successfully!")
    
    # 5) Model Performance Metrics
    y_pred = model.predict(X_test)

    r2 = r2_score(y_test, y_pred)
    mae = mean_absolute_error(y_test, y_pred)
    rmse = np.sqrt(mean_squared_error(y_test, y_pred))

    print("\n✅ Model Performance Metrics:")
    print(f"R-squared (R²): {r2:.4f}")
    print(f"Mean Absolute Error (MAE): {mae:.2f}")
    print(f"Root Mean Squared Error (RMSE): {rmse:.2f}")
    
    # 6) Save Model and Columns
    model_data = {
        "model": model,
        "columns": training_columns
    }
    
    with open(PKL_FILE_PATH, "wb") as f:
        pickle.dump(model_data, f)
        
    print(f"\nSUCCESS: Model and columns saved to: {PKL_FILE_PATH}")

except Exception as e:
    print(f"FATAL ERROR during script execution: {e}")