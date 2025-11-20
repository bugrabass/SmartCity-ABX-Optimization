import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import classification_report, confusion_matrix

def evaluate_model(y_true, y_pred, class_names):
    """
    Makale Tablo 5 ve Tablo 6 formatında raporlama.
    """
    print("\n=== Kapsamlı Performans Raporu ===")
    print(classification_report(y_true, y_pred, target_names=class_names))
    
    # Confusion Matrix Çizimi
    cm = confusion_matrix(y_true, y_pred)
    plt.figure(figsize=(8, 6))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
                xticklabels=class_names, yticklabels=class_names)
    plt.title('ABX Model - Confusion Matrix')
    plt.ylabel('Gerçek')
    plt.xlabel('Tahmin')
    plt.savefig('images/confusion_matrix.png')
    print("Confusion Matrix 'images/confusion_matrix.png' olarak kaydedildi.")
