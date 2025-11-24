import pandas as pd
import pickle
import numpy as np
import os
import sys

# 💡 ABSOLUTE PATHS CONFIGURATION
PKL_FILE_PATH = r"F:\Car_price/model.pkl"

def load_model_data():
    """Loads the model and the required columns from the pickle file."""
    try:
        if not os.path.exists(PKL_FILE_PATH):
            print(f"❌ ERROR: Model file not found at: {PKL_FILE_PATH}")
            sys.exit(1)
            
        with open(PKL_FILE_PATH, "rb") as f:
            saved = pickle.load(f)
        return saved["model"], saved["columns"]
    except Exception as e:
        print(f"❌ ERROR loading model data: {e}")
        sys.exit(1)

def prepare_input_data(columns):
    """
    Prepares a sample input dictionary ensuring all required columns are present.
    Example Car Data: BMW sedan, gas.
    """
    
    # 1. تهيئة قاموس البيانات بجميع الأعمدة وقيمة 0 الافتراضية
    new_car_data = {col: 0 for col in columns}
    
    # 2. تعيين قيم لبيانات سيارة مثال 
    
    # 2.1. الأعمدة الرقمية (Set actual numerical values)
    new_car_data['symboling'] = 1
    new_car_data['wheelbase'] = 101.2
    new_car_data['carlength'] = 176.8
    new_car_data['carwidth'] = 66.2
    new_car_data['carheight'] = 54.7
    new_car_data['curbweight'] = 2500
    new_car_data['enginesize'] = 140
    new_car_data['boreratio'] = 3.58
    new_car_data['stroke'] = 2.89
    new_car_data['compressionratio'] = 8.8
    new_car_data['horsepower'] = 120
    new_car_data['peakrpm'] = 4500
    new_car_data['citympg'] = 23
    new_car_data['highwaympg'] = 29
    
    # 2.2. الأعمدة التصنيفية (Set 1 for the existing features)
    
    # 💡 الشركة المصنعة (Maker) - BMW
    if 'Maker_bmw' in columns:
        new_car_data['Maker_bmw'] = 1 
        
    # نوع الوقود (Gas)
    if 'fueltype_gas' in columns:
        new_car_data['fueltype_gas'] = 1
        
    # نوع الهيكل (Sedan)
    if 'carbody_sedan' in columns:
        new_car_data['carbody_sedan'] = 1
        
    # نوع الدفع (RWD)
    if 'drivewheel_rwd' in columns:
        new_car_data['drivewheel_rwd'] = 1

    # 3. تحويل القاموس إلى DataFrame
    input_df = pd.DataFrame([new_car_data])
    
    # 4. إعادة ترتيب الأعمدة لضمان تطابقها مع الموديل
    input_df = input_df.reindex(columns=columns, fill_value=0)
    
    return input_df

def predict():
    """Main function to run the prediction."""
    # 1. تحميل الموديل والأعمدة المطلوبة
    model, columns = load_model_data()
    print("✔️ Model loaded successfully. Model expects {} features.".format(len(columns)))

    # 2. تجهيز بيانات الإدخال
    input_data_df = prepare_input_data(columns)
    print("✔️ Input data prepared ({} features).".format(input_data_df.shape[1]))
    
    # 3. التنبؤ
    prediction = model.predict(input_data_df)[0]

    # 4. طباعة النتيجة
    print("\n💰 Predicted Price:")
    print(f"${prediction:,.2f}")

if __name__ == "__main__":
    predict()