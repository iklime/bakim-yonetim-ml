import os

# TensorFlow oneDNN uyarılarını gizler
os.environ["TF_ENABLE_ONEDNN_OPTS"] = "0"

import numpy as np
import joblib
import pandas as pd  
from keras.layers import LSTM, Dense, Input
from keras.models import Sequential
from sklearn.preprocessing import MinMaxScaler

print("1. NASA C-MAPSS FD001 verisi okunuyor...")
# FD001: 26 sutun = id + cycle + 3 ayar + 21 sensor (s1-s21)
col_names = ["id", "cycle", "setting1", "setting2", "setting3"] + [
    f"s{i}" for i in range(1, 22)  # s1..s21 = 21 sensor
]
train_df = pd.read_csv(
    "train_FD001.txt", sep=r"\s+", header=None, names=col_names
)
print("Veri yuklendi. Boyut:", train_df.shape)
print("Cycle aralik (dogru olmali 1-362):", train_df['cycle'].min(), "-", train_df['cycle'].max())

print("2. RUL (Kalan Omur) hesaplaniyor (ham cycle birimiyle, scale edilmemis)...")
max_cycles = train_df.groupby("id")["cycle"].max().reset_index()
max_cycles.columns = ["id", "max"]
train_df = train_df.merge(max_cycles, on="id", how="left")
train_df["RUL"] = train_df["max"] - train_df["cycle"]
train_df = train_df.drop("max", axis=1)
print("RUL aralik:", train_df['RUL'].min(), "-", train_df['RUL'].max(), "cevrim")

print("3. Sensor verileri olceklendiriliyor (RUL HARICI!)...")
feature_cols = [
    col for col in train_df.columns if col not in ["id", "cycle", "RUL"]
]
scaler = MinMaxScaler()
# KRITIK: Sadece X ozelliklerini scale et, RUL'u dokundurma
train_df[feature_cols] = scaler.fit_transform(train_df[feature_cols])

print("4. Zaman pencereleri (Sliding Window) oluşturuluyor...")
sequence_length = 50  # Model, karar vermek için geçmiş 50 çevrime bakacak

def create_sequences(df, seq_length, cols):
    X, y = [], []
    # Her bir motor (id) için ayrı ayrı işlem yapıyoruz ki farklı motorların verileri birbirine karışmasın
    for engine_id, group in df.groupby("id"):
        data = group[cols].values
        labels = group["RUL"].values
        
        # Son 50'lik paketler (pencereler) oluşturuluyor
        for i in range(len(group) - seq_length + 1):
            X.append(data[i : i + seq_length])
            y.append(labels[i + seq_length - 1])
            
    return np.array(X), np.array(y)

X, y = create_sequences(train_df, sequence_length, feature_cols)
print(f"Yeni oluşturulan 3 Boyutlu Girdi Matrisi: {X.shape}")
print("(Örnek Sayısı, Zaman Adımı, Sensör Sayısı)")

print("5. Zaman Serisi Tahmini için LSTM Modeli kuruluyor...")
model = Sequential()
# Input shape artık (50, 23) boyutunda. Yani her tahminde geçmiş 50 satırı görecek.
model.add(Input(shape=(sequence_length, len(feature_cols))))
model.add(LSTM(50))
model.add(Dense(1))
model.compile(loss="mean_squared_error", optimizer="adam")

# Eğitimi başlatıyoruz
model.fit(X, y, epochs=20, batch_size=64, verbose=1)

print("6. Model kaydediliyor ve test ediliyor...")
model.save("nasa_rul_sequence_model.keras")

# Rastgele bir diziyi (örneğin 100. pencereyi) test edelim
ornek_dizi = X[100:101] # 1 örnek, 50 zaman adımı, özellikler
gercek_rul = y[100]
tahmin_edilen_rul = model.predict(ornek_dizi)

print("\n--- ZAMAN SERİSİ TREND ANALİZİ TAHMİNİ ---")
print(f"Motorun Gerçekte Kalan Ömrü (RUL): {gercek_rul} çevrim")
print(f"Modelin Geçmiş 50 Adıma Bakarak Tahmin Ettiği Kalan Ömür: {tahmin_edilen_rul[0][0]:.2f} çevrim")
# API'de kullanmak üzere ölçekleyiciyi (scaler) kaydediyoruz
joblib.dump(scaler, "nasa_scaler.pkl")
print("Scaler başarıyla kaydedildi!")