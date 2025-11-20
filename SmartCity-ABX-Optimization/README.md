# Yapay Zeka Tabanlı Akıllı Şehir Optimizasyonu: Deneysel Analizler (ABX Model)

Bu depo, **"Yapay Zeka Tabanlı Akıllı Şehir Optimizasyonu"** başlıklı araştırma makalesi için geliştirilen **Attention-BiLSTM-XGBoost (ABX)** hibrit modelinin kaynak kodlarını ve deneysel analizlerini içerir.

## 🔬 Model Mimarisi
Önerilen **ABX** modeli, akıllı şehir verilerindeki (hava kalitesi, trafik, enerji) karmaşık zamansal bağımlılıkları yakalamak için üç aşamalı bir yapı kullanır:
1. **BiLSTM:** Zamansal bağlamı öğrenir.
2. **Multi-Head Attention:** Kritik olayları (örn: trafik sıkışıklığı, kirlilik piki) vurgular.
3. **XGBoost:** Dikkat mekanizmasından gelen özellikleri kullanarak nihai sınıflandırmayı yapar.

## 📊 Veri Seti ve Metodoloji
*   **Kaynak:** UCI Air Quality Dataset + İBB Açık Veri (Simüle Edilmiş)
*   **Örnek Sayısı:** 30.000
*   **Sınıflar:** Optimal, Moderate, Poor, Critical
*   **Bölme Stratejisi:** Stratified Split (%70 Eğitim, %15 Doğrulama, %15 Kilitli Test)

## 🚀 Kurulum ve Çalıştırma

1. Depoyu klonlayın:
   ```bash
   git clone https://github.com/kullaniciadiniz/SmartCity-ABX-Optimization.git
   cd SmartCity-ABX-Optimization
   ```

2. Gerekli kütüphaneleri yükleyin:
   ```bash
   pip install -r requirements.txt
   ```

3. Deneyi başlatın:
   ```bash
   python main.py
   ```

## 📈 Sonuçlar (Özet)
Makalede sunulan Kilitli Test Seti sonuçlarına göre ABX modeli:
- **Accuracy:** %93.8
- **Critical Class F1-Score:** %90.2
- **Inference Time:** 7.3 ms

## 📁 Proje Yapısı
```
SmartCity-ABX-Optimization/
│
├── data/                    # Veri dosyaları
├── images/                  # Görselleştirmeler
├── src/
│   ├── __init__.py
│   ├── data_generator.py   # Sentetik veri üretici
│   ├── preprocessor.py     # Ön işleme ve Feature Engineering
│   ├── models.py           # ABX Hibrit Modeli
│   └── utils.py            # Metrikler ve Görselleştirme
├── main.py                 # Ana çalıştırma dosyası
├── requirements.txt        # Bağımlılıklar
└── README.md              # Dokümantasyon
```

## 🔑 Temel Özellikler
- **Cyclical Encoding:** Zamansal özelliklerin periyodik doğasını korur
- **Interaction Features:** Çapraz alan etkileşimlerini yakalar
- **Stratified Split:** Dengesiz sınıf dağılımını koruyarak bölme
- **Multi-Head Attention:** Kritik olayları vurgulama
- **Hybrid Architecture:** Derin öğrenme + Gradient Boosting kombinasyonu

## 👤 Yazar
**Buğrahan Baş**  
Kasım 2025

## 📄 Lisans
Bu proje akademik araştırma amaçlıdır.
