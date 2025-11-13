import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error

print("Ev Fiyatı Tahmin (Regresyon) Analizi Başlıyor...")

try:
    
    df = pd.read_csv("data.csv")
    print(f"Veri seti yüklendi, {df.shape[0]} satır, {df.shape[1]} sütun.")

    
    print("\nVeri bilgisi (Eksik Veri Kontrolü):")
    df.info()

    
    df = df[df['price'] > 0]
    df = df.dropna(subset=['price', 'bedrooms', 'bathrooms', 'city'])
    print(f"Temizleme sonrası {df.shape[0]} satır kaldı.")

   
    print("\nÖzellik Mühendisliği uygulanıyor...")
    
    
    df['effective_year'] = df.apply(lambda row: max(row['yr_built'], row['yr_renovated']), axis=1)
    
    
    df['age'] = 2015 - df['effective_year']
    
    print("Yeni 'age' (yaş) sütunu oluşturuldu.")

    
    drop_cols = [
        'price', 'date', 'street', 'statezip', 'country', 
        'yr_built', 'yr_renovated', 'effective_year'
    ]
    
    y = df['price']
    X = df.drop(columns=drop_cols)

    
    
    
    numeric_features = [
        'bedrooms', 'bathrooms', 'sqft_living', 'sqft_lot', 'floors',
        'sqft_above', 'sqft_basement', 'age', 'condition', 'view'
    ]
    
    categorical_features = ['city', 'waterfront']

    
    numeric_transformer = Pipeline(steps=[
        ('scaler', StandardScaler())
    ])

    
    categorical_transformer = Pipeline(steps=[
        ('onehot', OneHotEncoder(handle_unknown='ignore'))
    ])

    
    preprocessor = ColumnTransformer(
        transformers=[
            ('num', numeric_transformer, numeric_features),
            ('cat', categorical_transformer, categorical_features)
        ],
        remainder='passthrough' 
    )
    
    print("Sayısal ve kategorik veriler için ön işleme (preprocessor) tanımlandı.")

    
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, 
        test_size=0.2,  
        random_state=42 
    )
    print(f"\nEğitim seti: {len(X_train)}, Test seti: {len(X_test)}")

    

    
    pipeline_lr = Pipeline(steps=[
        ('preprocessor', preprocessor),
        ('model', LinearRegression())
    ])

    
    pipeline_ridge = Pipeline(steps=[
        ('preprocessor', preprocessor),
        ('model', Ridge(alpha=1.0))
    ])

    
    print("\nModel 1: Lineer Regresyon eğitiliyor...")
    pipeline_lr.fit(X_train, y_train)
    print("Lineer Regresyon eğitildi.")

    print("\nModel 2: Ridge Regresyon eğitiliyor...")
    pipeline_ridge.fit(X_train, y_train)
    print("Ridge Regresyon eğitildi.")

    
    print("\n--- MODEL DEĞERLENDİRME ---")

    
    y_pred_lr = pipeline_lr.predict(X_test)     
    y_pred_ridge = pipeline_ridge.predict(X_test)

    
    def calculate_metrics(y_true, y_pred, model_name):
        mae = mean_absolute_error(y_true, y_pred)
        mse = mean_squared_error(y_true, y_pred)
        rmse = np.sqrt(mse)
        
        print(f"\n--- {model_name} Sonuçları (Test Seti) ---")
        print(f"MAE (Ortalama Mutlak Hata): ${mae:,.2f}")
        print(f"RMSE (Kök Ortalama Kare Hata): ${rmse:,.2f}")
        
        print(f" (Karşılaştırma: Test setindeki ortalama ev fiyatı: ${y_true.mean():,.2f})")

    
    calculate_metrics(y_test, y_pred_lr, "Lineer Regresyon")
    calculate_metrics(y_test, y_pred_ridge, "Ridge Regresyon")

except FileNotFoundError:
    print(f"HATA: 'data.csv' dosyası bulunamadı.")
except Exception as e:
    print(f"Analiz sırasında bir hata oluştu: {e}")