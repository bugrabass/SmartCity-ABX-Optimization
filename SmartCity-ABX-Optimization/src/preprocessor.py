import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler
from sklearn.impute import KNNImputer
from scipy.signal import savgol_filter

class SmartCityPreprocessor:
    def __init__(self):
        self.scaler = StandardScaler()
        
    def process(self, df):
        print("--- Ön İşleme Başlatılıyor ---")
        
        # 1. Tarihsel Özellikler
        df['hour'] = df['Date'].dt.hour
        df['month'] = df['Date'].dt.month
        
        # 2. Cyclical Encoding (Makale Denklem 1 ve 2)
        df['Hour_sin'] = np.sin(2 * np.pi * df['hour'] / 24)
        df['Hour_cos'] = np.cos(2 * np.pi * df['hour'] / 24)
        
        # 3. Interaction Features (Makale Bölüm 1.1.2 - Madde 5)
        # Traffic x Air Interaction
        df['Traffic_Air_Interaction'] = df['Traffic_Density_Index'] * df['CO(GT)']
        # Energy x Temp Interaction
        df['Energy_Temp_Interaction'] = df['Building_Energy_Consumption'] * df['Temperature']
        
        # 4. Aykırı Değer ve Gürültü Temizleme (Savitzky-Golay)
        # Makalede sensör gürültüsü için kullanıldığı belirtildi.
        numeric_cols = ['CO(GT)', 'NO2(GT)', 'Traffic_Density_Index']
        for col in numeric_cols:
            df[col] = savgol_filter(df[col], window_length=5, polyorder=2)
            
        # 5. Gereksiz Kolonları Atma
        drop_cols = ['Date', 'hour', 'month']
        df = df.drop(columns=drop_cols)
        
        return df

    def scale_features(self, X_train, X_test, X_val):
        # StandardScaler (Z-score)
        X_train_scaled = self.scaler.fit_transform(X_train)
        X_test_scaled = self.scaler.transform(X_test)
        X_val_scaled = self.scaler.transform(X_val)
        return X_train_scaled, X_test_scaled, X_val_scaled
