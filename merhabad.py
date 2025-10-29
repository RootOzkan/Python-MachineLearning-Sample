# Gerekli kütüphaneleri import et
from sklearn.datasets import load_iris 
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier 
from sklearn.metrics import accuracy_score # <-- YENİ EKLENDİ

# 1. Veri setini yükle
iris_data = load_iris()

# 2. DataFrame'e dönüştür
df = pd.DataFrame(data=iris_data.data, columns=iris_data.feature_names)

# 3. 'tür' sütununu ekle
df['tür'] = iris_data.target

# Adım 3: Veriyi X ve y olarak ayır
X = df.drop('tür', axis=1)
y = df['tür']

# Adım 4: Veriyi Eğitim ve Test Setlerine Ayır
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Adım 5: Modeli Oluşturma
model = KNeighborsClassifier(n_neighbors=3)

# Adım 6: Modeli Eğitme
model.fit(X_train, y_train)

# Adım 7: Tahmin Yaptırma
tahminler = model.predict(X_test)

# Adım 8: Başarıyı Değerlendirme # <-- YENİ EKLENDİ
dogruluk_skoru = accuracy_score(y_test, tahminler)

# Sonucu yazdır
print("\n--- 🏆 MODELİN BAŞARISI 🏆 ---")
print(f"Modelin Test Başarısı: %{dogruluk_skoru * 100:.2f}")