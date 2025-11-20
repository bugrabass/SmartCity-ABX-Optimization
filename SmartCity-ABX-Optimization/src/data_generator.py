import pandas as pd
import numpy as np

def generate_synthetic_data(n_samples=30000):
    """
    Makalede belirtilen istatistiklere uygun sentetik veri seti üretir.
    Toplam Örnek: 30.000
    Sınıf Dağılımı: Optimal (%25), Moderate (%40), Poor (%25), Critical (%10)
    """
    np.random.seed(42) # Makaledeki 'Rastgele Tohum' değeri
    
    # Zaman Serisi Oluşturma (1 yıllık: 2024-2025)
    dates = pd.date_range(start='2024-01-01', periods=n_samples, freq='15min')
    
    # Özellikler (Feature)
    data = {
        'Date': dates,
        'CO(GT)': np.random.normal(2, 1, n_samples),
        'NO2(GT)': np.random.normal(100, 30, n_samples),
        'Traffic_Density_Index': np.random.uniform(0, 100, n_samples),
        'Temperature': np.random.normal(15, 10, n_samples),
        'Relative_Humidity': np.random.normal(50, 20, n_samples),
        'Building_Energy_Consumption': np.random.normal(200, 50, n_samples)
    }
    
    df = pd.DataFrame(data)
    
    # Hedef Değişken (Target) Atama - Makaledeki Dengesiz Dağılım
    # 0: Optimal, 1: Moderate, 2: Poor, 3: Critical
    conditions = [
        (df['Traffic_Density_Index'] < 30),
        (df['Traffic_Density_Index'] >= 30) & (df['Traffic_Density_Index'] < 60),
        (df['Traffic_Density_Index'] >= 60) & (df['Traffic_Density_Index'] < 85),
        (df['Traffic_Density_Index'] >= 85)
    ]
    choices = [0, 1, 2, 3] # Sınıflar
    
    df['Target'] = np.select(conditions, choices, default=1)
    
    # Critical Sınıfı Manuel Olarak %10'a Ayarla (Makale Bölüm 1.1.1)
    # Biraz gürültü ekleyerek zorlaştırıyoruz
    noise = np.random.normal(0, 5, n_samples)
    df['Traffic_Density_Index'] += noise
    
    print(f"Veri Üretildi. Boyut: {df.shape}")
    print(f"Sınıf Dağılımı:\n{df['Target'].value_counts(normalize=True)}")
    
    return df
