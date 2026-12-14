# Akıllı Bakım Yönetim Sistemi – ML Servisi

Sensör verilerinden makine arızası olasılığını tahmin eden Python servisi. Model scikit-learn ile eğitilir, FastAPI üzerinden `POST /tahmin` ucuyla sunulur. Bu servisi doğrudan frontend değil, backend (Spring Boot) çağırır.

> Sistemin diğer parçaları: `backend/` (Spring Boot API) ve `frontend/` (React arayüzü).

## Teknolojiler

| Teknoloji | Kullanım amacı |
| --- | --- |
| Python `<sürüm>` | Dil |
| FastAPI + Uvicorn | REST servisi |
| scikit-learn | RandomForest modeli |
| joblib | Eğitilmiş modelin dosyaya kaydedilmesi ve yüklenmesi |
| pandas | Veri okuma ve hazırlama |

## Kurulum

```bash
python -m venv venv
source venv/bin/activate        # Windows: venv\Scripts\activate
pip install -r requirements.txt
```

`requirements.txt` yoksa:

```bash
pip install fastapi uvicorn scikit-learn joblib pandas
```

## Modeli eğitme

```bash
python train_model.py
```

Script veri setini okur, modeli eğitir, metrikleri yazdırır ve modeli `<model_dosyasi>.joblib` olarak kaydeder. Servisi ilk kez çalıştırmadan önce bu adım bir kez yapılmalıdır.

### Veri seti

[AI4I 2020 Predictive Maintenance Dataset](https://archive.ics.uci.edu/dataset/601/ai4i+2020+predictive+maintenance+dataset) (UCI):

- 10.000 kayıt, 339 arıza (yaklaşık %3,4, dengesiz veri)
- Gerçek bakım verisini yansıtacak şekilde üretilmiş sentetik bir veri setidir.

Dosyayı `<veri_dosyasi_yolu>` konumuna koyun.

### Kullanılan özellikler

Makine tipi (L/M/H, LabelEncoder ile sayıya çevrilir), hava sıcaklığı, işlem sıcaklığı, dönüş hızı, tork, alet aşınması.

`TWF`, `HDF`, `PWF`, `OSF` ve `RNF` sütunları arızanın türünü gösterdiği için **bilerek modele dahil edilmez**. Bu sütunlar dahil edilseydi model cevabı önceden görmüş olurdu (veri sızıntısı).

### Model

```python
RandomForestClassifier(n_estimators=200, max_depth=10, class_weight="balanced")
```

- Veri %80 eğitim / %20 test olarak, arıza oranı korunarak (stratified) ayrılır.
- Veri dengesiz olduğu için değerlendirmede accuracy yerine recall ve F1 öne çıkarılır.

## Servisi çalıştırma

```bash
uvicorn predict_api:app --port 8000
```

Servis `http://localhost:8000` adresinde çalışır. FastAPI'nin otomatik dokümantasyonu:

```
http://localhost:8000/docs
```

## API

### `POST /tahmin`

İstek gövdesi (alan adlarını `predict_api.py`'deki modele göre düzenleyin):

```json
{
  "<makine_tipi>": "M",
  "<hava_sicakligi>": 298.1,
  "<islem_sicakligi>": 308.6,
  "<donus_hizi>": 1551,
  "<tork>": 42.8,
  "<alet_asinmasi>": 0
}
```

Yanıt:

```json
{
  "ariza_olasiligi": 0.12,
  "ariza_tahmini": 0,
  "guven_skoru": 0.88
}
```

| Alan | Anlamı |
| --- | --- |
| `ariza_olasiligi` | Modelin hesapladığı arıza olasılığı (0–1) |
| `ariza_tahmini` | 1 = arıza bekleniyor, 0 = beklenmiyor |
| `guven_skoru` | Tahminin güven skoru |

> Örnek değerler yalnızca biçimi göstermek içindir.

## Ekip

- Sinan Sarıtaş
- İklime Hatun Kurt

İnternet Programlama dersi dönem projesi, 2026.
