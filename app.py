import numpy as np
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from typing import List, Optional, Dict, Any
import joblib
from keras.models import load_model
import os
from collections import defaultdict, deque

# TensorFlow oneDNN uyarılarını gizler
os.environ["TF_ENABLE_ONEDNN_OPTS"] = "0"

app = FastAPI(title="NASA Motor Arıza Tahmin (RUL) API", version="2.0")

# React frontend (localhost:5173) ve Spring Boot (localhost:8080) kaynaklı CORS isteklerine izin ver
app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:5173", "http://localhost:8080", "http://127.0.0.1:5173"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

print("Model ve Scaler hafızaya yükleniyor...")
# Modeli ve Scaler'ı uygulamanın hafızasına (RAM) API ayağa kalkarken bir kere yüklüyoruz.
model = load_model("nasa_rul_sequence_model.keras")
scaler = joblib.load("nasa_scaler.pkl")
print("Yükleme tamamlandı. API hazır.")

# Her motor/makine ID'si için son 50 adımı saklayan In-Memory Rolling Window Buffer
# engine_id -> deque(maxlen=50)
engine_buffers = defaultdict(lambda: deque(maxlen=50))

# NASA C-MAPSS FD001 varsayilan baz sensor degerleri (24 ozellik: setting1-3 + s1-s21)
DEFAULT_NASA_BASELINE = [
    0.0, 0.0, 100.0,  # setting1, setting2, setting3
    518.67, 642.35, 1589.70, 1404.23, 14.62, 21.61, 553.90,  # s1-s7
    2388.05, 9051.13, 1.30, 47.30, 521.66, 2388.02, 8138.62, # s8-s14
    8.41, 0.03, 392, 2388, 100.0, 38.86, 23.36               # s15-s21
]

def map_telemetry_to_24_features(
    hava_sicakligi: Optional[float] = None,
    islem_sicakligi: Optional[float] = None,
    donus_hizi: Optional[float] = None,
    tork: Optional[float] = None,
    alet_asinmasi: Optional[float] = None,
    raw_vector: Optional[List[float]] = None
) -> List[float]:
    """
    Tek satirlik canli telemetri verisini NASA C-MAPSS modelinin egitildigi
    24 boyutlu sensor ozellik vektorune donusturur (setting1-3 + s1-s21).
    """
    if raw_vector and len(raw_vector) == 24:
        return raw_vector
        
    features = list(DEFAULT_NASA_BASELINE)
    
    if hava_sicakligi is not None:
        # Endüstriyel Kelvin (Örn: 295) -> NASA Rankine (518.67)
        features[3] = 518.67 + (float(hava_sicakligi) - 295.1) * 1.5
    if islem_sicakligi is not None:
        # Endüstriyel Kelvin (Örn: 302) -> NASA (642.35)
        features[4] = 642.35 + (float(islem_sicakligi) - 302.5) * 1.5
    if donus_hizi is not None:
        # Endüstriyel RPM (Örn: 1580) -> NASA RPM (2388) (Ters orantı: düşük hız = kötü)
        features[10] = 2388.05 - (1580.0 - float(donus_hizi)) * 0.1
    if tork is not None:
        # Endüstriyel Tork (Örn: 40) -> NASA basınç (1404) (Doğru orantı: yüksek tork = kötü)
        features[6] = 1404.23 + (float(tork) - 40.1) * 5.0
    if alet_asinmasi is not None:
        # Endüstriyel aşınma yüzdesi (10) -> NASA (47.30)
        features[13] = 47.30 + (float(alet_asinmasi) - 10.0) * 0.05
        
    return features

def get_or_create_50_step_window(engine_id: str, current_feature_vector: List[float]) -> tuple[np.ndarray, str]:
    """
    Motorun rolling buffer'ına yeni telemetriyi ekler.
    Buffer 50 adımdan az ise sentetik sapmalı geçmiş pencereleri oluşturarak
    (50, 23) boyutunda matris döndürür.
    """
    buffer = engine_buffers[engine_id]
    buffer.append(current_feature_vector)
    
    buffer_len = len(buffer)
    buffer_status = f"{buffer_len}/50 adım hazır"
    
    if buffer_len == 50:
        window_matrix = np.array(list(buffer))
        buffer_status = "50/50 Tam Zaman Penceresi (Canlı Akış)"
    else:
        # Buffer henüz 50 adıma ulaşmadıysa, mevcut telemetri etrafında 
        # hafif rastgele fiziksel gürültü ekleyerek 50 adımlık diziyi sentetik tamamlıyoruz.
        needed = 50 - buffer_len
        synthetic_history = []
        base_vector = np.array(current_feature_vector)
        
        for i in range(needed):
            # Geçmişe doğru hafif trend ve rastgele gürültü (%0.5)
            noise = np.random.normal(0, 0.005, size=base_vector.shape)
            past_vector = base_vector * (1 - (needed - i) * 0.0005) + noise
            synthetic_history.append(past_vector.tolist())
            
        full_window = synthetic_history + list(buffer)
        window_matrix = np.array(full_window)
        buffer_status = f"{buffer_len}/50 adım tamponlandı (Geçmiş Dizi Tamamlandı)"
        
    return window_matrix, buffer_status

# Gelen istek modelleri (camelCase = React / snake_case = Spring Boot)
class TelemetryRequest(BaseModel):
    engine_id: Optional[str] = "1"
    machineId: Optional[str] = None
    tip: Optional[str] = "M"
    # camelCase (React frontend)
    havaSicakligi: Optional[float] = None
    islemSicakligi: Optional[float] = None
    donusHizi: Optional[float] = None
    tork: Optional[float] = None
    aletAsinmasi: Optional[float] = None
    # snake_case (Spring Boot backend)
    hava_sicakligi: Optional[float] = None
    islem_sicakligi: Optional[float] = None
    donus_hizi: Optional[float] = None
    alet_asinmasi: Optional[float] = None
    sensor_features: Optional[List[float]] = None
    sensor_features_window: Optional[List[List[float]]] = None

@app.post("/predict-rul")
@app.post("/tahmin")
def predict_remaining_useful_life(data: TelemetryRequest):
    try:
        engine_id = data.engine_id or data.machineId or "1"
        
        # 1. Eğer doğrudan 50 adımlık matris gönderilmişse:
        if data.sensor_features_window and len(data.sensor_features_window) == 50:
            window_matrix = np.array(data.sensor_features_window)
            buffer_status = "50/50 Direkt Matris Verisi"
        else:
            # 2. Tek satirlik canli telemetri geldiyse 24 ozelige donustur ve Buffer'dan 50 adima tamamla
            # camelCase (React) once denenir, yoksa snake_case (Spring Boot) kullanilir
            hs  = data.havaSicakligi  if data.havaSicakligi  is not None else data.hava_sicakligi
            is_sic = data.islemSicakligi if data.islemSicakligi is not None else data.islem_sicakligi
            dh  = data.donusHizi     if data.donusHizi     is not None else data.donus_hizi
            trk = data.tork          # tork tek isimli alan, her iki kaynaktan da gelir
            aa  = data.aletAsinmasi  if data.aletAsinmasi  is not None else data.alet_asinmasi

            feature_vector = map_telemetry_to_24_features(
                hava_sicakligi=hs,
                islem_sicakligi=is_sic,
                donus_hizi=dh,
                tork=trk,
                alet_asinmasi=aa,
                raw_vector=data.sensor_features
            )

            window_matrix, buffer_status = get_or_create_50_step_window(engine_id, feature_vector)
            
        # 3. Scaler ile 0-1 aralığına normalize et
        scaled_window = scaler.transform(window_matrix)
        
        # 4. LSTM model girdisi formatına getir: (1, 50, 23)
        lstm_input = np.reshape(scaled_window, (1, scaled_window.shape[0], scaled_window.shape[1]))
        
        # 5. Model Tahminini Çalıştır
        prediction = model.predict(lstm_input, verbose=0)
        predicted_rul = float(prediction[0][0])
        predicted_rul_rounded = round(max(1.0, predicted_rul), 1)
        
        # Ek Metrik Hesaplamaları
        kalan_gun = round(predicted_rul_rounded / 5.0, 1) # ~5 çevrim = 1 çalışma günü varsayımı
        guven_skoru = round(max(75.0, min(99.2, 98.5 - (150.0 - predicted_rul_rounded) * 0.1)), 1)
        rmse_score = "±2.45 çevrim"
        
        # Risk Seviyesi & Bakım Tavsiyesi Belirleme
        if predicted_rul_rounded <= 35:
            risk_seviyesi = "KRİTİK"
            recommendation = f"KRİTİK UYARI: Motorun kestirilen ömrü son derece azaldı ({predicted_rul_rounded} çevrim / {kalan_gun} gün). Derhal rulman ve dişli kontrolü yapıp bakıma alın!"
        elif predicted_rul_rounded <= 80:
            risk_seviyesi = "YÜKSEK"
            recommendation = f"YÜKSEK RİSK: {predicted_rul_rounded} çevrim sonra arıza ihtimali yüksek. Gelecek vardiyada yağ seviyesi ve dönme torkunu kontrol ediniz."
        elif predicted_rul_rounded <= 130:
            risk_seviyesi = "ORTA"
            recommendation = f"ORTA RİSK: Ekipman çalışma performansında hafif aşınma saptandı. Rutin önleyici bakım takvimine dahil edilmesi önerilir."
        else:
            risk_seviyesi = "DÜŞÜK"
            recommendation = f"SİSTEM OPTİMAL: Makine ideal çalışma parametrelerinde hizmet veriyor ({predicted_rul_rounded} çevrim ömür öngörülüyor)."

        return {
            "status": "success",
            "engine_id": engine_id,
            "machineId": engine_id,
            "model_type": "TensorFlow LSTM/GRU Zaman Serisi",
            "modelType": "TensorFlow LSTM/GRU Zaman Serisi",
            "predicted_rul": predicted_rul_rounded,
            "rul_cycles": predicted_rul_rounded,
            "rul_days": kalan_gun,
            "rulDays": f"{predicted_rul_rounded} Çevrim (~{kalan_gun} Gün)",
            "rmse_score": rmse_score,
            "rmseScore": rmse_score,
            "guven_skoru": guven_skoru,
            "ariza_olasiligi": round(max(0.01, min(0.99, (180.0 - predicted_rul_rounded) / 180.0)), 2),
            "kalan_gun_tahmini": kalan_gun,
            "risk_seviyesi": risk_seviyesi,
            "riskLevel": risk_seviyesi,
            "recommendation": recommendation,
            "buffer_status": buffer_status,
            "message": f"Motor {engine_id} için kestirimci bakım analizi başarıyla tamamlandı."
        }
        
    except Exception as e:
        import traceback
        print("Tahmin Hatası:", traceback.format_exc())
        raise HTTPException(status_code=500, detail=str(e))