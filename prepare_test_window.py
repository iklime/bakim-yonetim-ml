import pandas as pd
import json

col_names = ["id", "cycle", "setting1", "setting2", "setting3"] + [f"s{i}" for i in range(1, 21)]
df = pd.read_csv("train_FD001.txt", sep=r"\s+", header=None, names=col_names)

feature_cols = [c for c in df.columns if c not in ["id", "cycle"]]

motor_verisi = df[df["id"] == 1].sort_values("cycle")
son_50 = motor_verisi.tail(50)

if len(son_50) < 50:
    print(f"UYARI: motor 1'de sadece {len(son_50)} satir var, 50'den az")
else:
    pencere = son_50[feature_cols].values.tolist()
    with open("ornek_50_satir.json", "w") as f:
        json.dump(pencere, f)
    print(f"Hazir: {len(pencere)} satir, her satirda {len(pencere[0])} sutun")
    print("Dosya kaydedildi: ornek_50_satir.json")
