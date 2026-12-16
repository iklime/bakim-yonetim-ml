# Akıllı Bakım Yönetim Sistemi – ML Servisi

Makinenin kalan faydalı ömrünü (RUL – Remaining Useful Life) tahmin eden Python servisi. Model, NASA C-MAPSS verisiyle eğitilmiş bir **LSTM** zaman serisi modelidir (TensorFlow/Keras) ve FastAPI üzerinden `POST /predict-rul` ucuyla sunulur. Bu servisi doğrudan frontend değil, backend (Spring Boot) çağırır.

> Sistemin diğer parçaları: [`bakim-yonetim-backend`](https://github.com/iklime/bakim-yonetim-backend) (Spring Boot API) ve [`bakim-yonetim-frontend`](https://github.com/iklime/bakim-yonetim-frontend) (React arayüzü).

## Teknolojiler

| Teknoloji | Kullanım amacı |
| --- | --- |
| Python 3 (3.14 ile test edildi) | Dil |
| FastAPI + Uvicorn | REST servisi |
| TensorFlow / Keras | LSTM modeli |
| scikit-learn | `MinMaxScaler` ile özellik ölçekleme |
| pandas, NumPy | Veri okuma ve hazırlama |
| joblib | Scaler'ın dosyaya kaydedilmesi ve yüklenmesi |

## Kurulum

```bash
python3 -m venv venv
source venv/bin/activate        # Windows: venv\Scripts\activate
pip install fastapi uvicorn tensorflow keras scikit-learn joblib pandas numpy
```

## Dosyalar

| Dosya | Açıklama |
| --- | --- |
| `nasa_train.py` | Modeli eğitir, `nasa_rul_sequence_model.keras` ve `nasa_scaler.pkl` dosyalarını üretir |
| `app.py` | FastAPI servisi |
| `train_FD001.txt` | Eğitim verisi (NASA C-MAPSS FD001) |
| `nasa_rul_sequence_model.keras` | Eğitilmiş model (servis açılırken yüklenir) |
| `nasa_scaler.pkl` | Eğitimde kullanılan ölçekleyici (servis açılırken yüklenir) |
| `prepare_test_window.py` | Test için 50 satırlık örnek pencere üretir (`ornek_50_satir.json`) |

## Modeli eğitme

```bash
python nasa_train.py
```

Script veriyi okur, her kayıt için RUL değerini hesaplar, modeli 20 epoch eğitir; model ve scaler dosyalarını kaydeder. Bu iki dosya zaten varsa servisi çalıştırmak için tekrar eğitmek gerekmez.

### Veri seti

NASA C-MAPSS Turbofan Engine Degradation Simulation veri setinin **FD001** alt kümesi (NASA Prognostics Center of Excellence veri deposu):

- 100 motorun, arızalanana kadar çevrim çevrim kaydedilmiş simülasyon verisi
- Her satır: motor no, çevrim no, 3 çalışma ayarı, 21 sensör ölçümü
- Gerçek motor verisi değil, NASA'nın simülasyonla ürettiği bir veri setidir.

### Model

- **Girdi:** son 50 çevrimlik pencere × 24 özellik (3 ayar + 21 sensör), `MinMaxScaler` ile 0–1 aralığına ölçeklenir.
- **Hedef:** RUL = motorun son çevrimi − mevcut çevrim (ölçeklenmez, çevrim biriminde kalır).
- **Mimari:**

  ```python
  Sequential([Input((50, 24)), LSTM(50), Dense(1)])
  # loss="mean_squared_error", optimizer="adam", epochs=20, batch_size=64
  ```

- Pencereler her motor için ayrı oluşturulur; farklı motorların verisi aynı pencereye karışmaz.

### Canlı veriyle kullanım

Sistemdeki makinelerden gelen değerler (hava/işlem sıcaklığı, dönüş hızı, tork, alet aşınması) NASA verisiyle aynı türden değildir. `app.py` bu değerleri doğrusal bir dönüşümle NASA sensörlerinin karşılığına eşler, diğer sensörler için FD001'in tipik değerlerini kullanır.

Her makine için son 50 ölçüm bellekte tutulur. 50 ölçüm birikmeden yapılan tahminlerde eksik geçmiş, son ölçümün etrafına küçük rastgele sapmalar eklenerek tamamlanır. Bu nedenle sonuçlar bir demo/prototip niteliğindedir.

## Servisi çalıştırma

```bash
uvicorn app:app --reload --port 8000
```

Servis `http://localhost:8000` adresinde çalışır. FastAPI'nin otomatik dokümantasyonu:

```
http://localhost:8000/docs
```

## API

### `POST /predict-rul`

`POST /tahmin` aynı işi yapan ikinci addır.

İstek gövdesi (backend bu biçimde gönderir; camelCase alan adları da kabul edilir):

```json
{
  "engine_id": "16",
  "tip": "M",
  "hava_sicakligi": 298.1,
  "islem_sicakligi": 308.5,
  "donus_hizi": 1540,
  "tork": 42.1,
  "alet_asinmasi": 15
}
```

Alternatif olarak `sensor_features` (24 değerlik tek satır) veya `sensor_features_window` (50 × 24 matris) doğrudan gönderilebilir.

Yanıttaki başlıca alanlar:

```json
{
  "status": "success",
  "engine_id": "16",
  "predicted_rul": 96.0,
  "kalan_gun_tahmini": 19.2,
  "risk_seviyesi": "ORTA",
  "guven_skoru": 93.1,
  "ariza_olasiligi": 0.47,
  "recommendation": "ORTA RİSK: ...",
  "buffer_status": "50/50 Tam Zaman Penceresi (Canlı Akış)"
}
```

| Alan | Anlamı |
| --- | --- |
| `predicted_rul` | Modelin tahmin ettiği kalan ömür (çevrim) |
| `kalan_gun_tahmini` | Çevrimin güne çevrilmiş hali (5 çevrim ≈ 1 gün varsayımı) |
| `risk_seviyesi` | RUL'e göre: ≤35 `KRİTİK`, ≤80 `YÜKSEK`, ≤130 `ORTA`, üstü `DÜŞÜK` |
| `guven_skoru`, `ariza_olasiligi` | RUL değerinden sabit bir formülle hesaplanan gösterge değerler; modelin doğrudan çıktısı değildir |
| `recommendation` | Risk seviyesine göre hazır bakım tavsiyesi |

> Örnek değerler yalnızca biçimi göstermek içindir.

## Ekip

- Sinan Sarıtaş
- İklime Hatun Kurt

İnternet Programlama dersi dönem projesi, 2026.
