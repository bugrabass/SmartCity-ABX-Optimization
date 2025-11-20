import tensorflow as tf
from tensorflow.keras.layers import Input, Bidirectional, LSTM, Dense, Dropout, Layer, GlobalAveragePooling1D
from tensorflow.keras.models import Model
from xgboost import XGBClassifier

class AttentionLayer(Layer):
    """
    Makale Bölüm 1.4.1: Multi-Head Attention Mekanizması
    """
    def __init__(self, num_heads=4, key_dim=32, **kwargs):
        super(AttentionLayer, self).__init__(**kwargs)
        self.mha = tf.keras.layers.MultiHeadAttention(num_heads=num_heads, key_dim=key_dim)
        self.layernorm = tf.keras.layers.LayerNormalization()
        self.add = tf.keras.layers.Add()

    def call(self, x):
        attn_output = self.mha(x, x)
        return self.add([x, attn_output]) # Residual connection

def build_bilstm_attention_model(input_shape, n_classes=4):
    """
    Makale Şekil 1: ABX Mimarisi (Derin Öğrenme Kısmı)
    BiLSTM (128 units) -> Attention -> Dense
    """
    inputs = Input(shape=input_shape)
    
    # BiLSTM Katmanı (128 units, tanh activation)
    x = Bidirectional(LSTM(128, return_sequences=True, dropout=0.4))(inputs)
    
    # Attention Katmanı
    x = AttentionLayer(num_heads=4, key_dim=32)(x)
    
    # Özellik Çıkarımı için Pooling
    x = GlobalAveragePooling1D()(x)
    
    # Feature Extraction Layer (Bu katmanın çıktısı XGBoost'a gidecek)
    features = Dense(32, activation='relu', name='feature_extractor')(x)
    
    # Geçici Sınıflandırma (Eğitim için)
    outputs = Dense(n_classes, activation='softmax')(features)
    
    model = Model(inputs=inputs, outputs=outputs)
    return model

class ABXHybrid:
    """
    Attention-BiLSTM-XGBoost Hibrit Yapısı
    """
    def __init__(self, input_shape):
        self.dl_model = build_bilstm_attention_model(input_shape)
        # Makale Tablo 2: XGBoost Hiperparametreleri
        self.xgb_classifier = XGBClassifier(
            n_estimators=200,
            max_depth=6,
            learning_rate=0.05,
            subsample=0.8,
            objective='multi:softprob',
            eval_metric='mlogloss',
            random_state=42
        )
    
    def train(self, X_train, y_train, X_val, y_val):
        # Adım 1: BiLSTM + Attention Eğitimi
        print("Adım 1: Derin Öğrenme Modeli Eğitiliyor...")
        self.dl_model.compile(optimizer=tf.keras.optimizers.Adam(learning_rate=0.0005),
                              loss='sparse_categorical_crossentropy',
                              metrics=['accuracy'])
        
        # Early Stopping (Makale Bölüm 1.2.3)
        es = tf.keras.callbacks.EarlyStopping(patience=20, restore_best_weights=True)
        
        self.dl_model.fit(X_train, y_train, 
                          validation_data=(X_val, y_val),
                          epochs=10, # Demo için az tuttum, makalede 200
                          batch_size=32,
                          callbacks=[es],
                          verbose=1)
        
        # Adım 2: Özellik Çıkarımı (Feature Extraction)
        print("Adım 2: Attention Katmanından Özellikler Çıkarılıyor...")
        feature_extractor = Model(inputs=self.dl_model.input, 
                                  outputs=self.dl_model.get_layer('feature_extractor').output)
        
        X_train_features = feature_extractor.predict(X_train)
        X_val_features = feature_extractor.predict(X_val)
        
        # Adım 3: XGBoost ile Son Karar
        print("Adım 3: XGBoost Eğitiliyor...")
        self.xgb_classifier.fit(X_train_features, y_train, 
                                eval_set=[(X_val_features, y_val)], 
                                verbose=False)
        
        self.feature_model = feature_extractor

    def predict(self, X_test):
        # Önce DL modelden özellik çıkar
        features = self.feature_model.predict(X_test)
        # Sonra XGBoost ile tahmin et
        return self.xgb_classifier.predict(features)
