import threading
import time
import webview
from flask import Flask, jsonify, request
import numpy as np
import pandas as pd
import sklearn.datasets._base
from sklearn.datasets import fetch_california_housing
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestRegressor
from sklearn.neural_network import MLPRegressor
from sklearn.metrics import r2_score, mean_squared_error, mean_absolute_error

# sklearn açıklama dosyası hatasını engelle
sklearn.datasets._base.load_descr = lambda name: ""

MEVCUT_YIL = 2026
DEPREM_YILI = 1999
KUR_TL = 50.95

app = Flask(__name__)

# Modelleri başlangıçta eğit
veri = fetch_california_housing(as_frame=True)
X, y = veri.data, veri.target
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

rf_model = RandomForestRegressor(n_estimators=100, random_state=42, n_jobs=-1)
rf_model.fit(X_train, y_train)
rf_pred = rf_model.predict(X_test)

mlp_model = MLPRegressor(hidden_layer_sizes=(64, 32, 16), max_iter=300, random_state=42, early_stopping=True)
mlp_model.fit(X_train_scaled, y_train)
mlp_pred = mlp_model.predict(X_test_scaled)

ORTALAMALAR = X.mean()
GELIR_MIN, GELIR_MAX = X["MedInc"].min(), X["MedInc"].max()
NUFUS_MIN, NUFUS_MAX = X["Population"].min(), X["Population"].max()

RF_METRIK = f"R²: {r2_score(y_test, rf_pred):.3f} | RMSE: {np.sqrt(mean_squared_error(y_test, rf_pred)):.3f} | MAE: {mean_absolute_error(y_test, rf_pred):.3f}"
MLP_METRIK = f"R²: {r2_score(y_test, mlp_pred):.3f} | RMSE: {np.sqrt(mean_squared_error(y_test, mlp_pred)):.3f} | MAE: {mean_absolute_error(y_test, mlp_pred):.3f}"

HTML = f"""<!DOCTYPE html>
<html lang="tr">
<head>
<meta charset="UTF-8">
<style>
  * {{ box-sizing: border-box; font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif; }}
  body {{ margin: 0; padding: 24px; background: #FFFFFF; color: #111827; }}
  h1 {{ text-align: center; margin: 0 0 4px; font-size: 22px; }}
  .sub {{ text-align: center; color: #4B5563; font-size: 13px; margin-bottom: 20px; }}
  .panel {{ background: #F9FAFB; border: 1px solid #E5E7EB; border-radius: 12px; padding: 18px 22px; display: grid; grid-template-columns: 1fr 1fr; gap: 16px 28px; margin-bottom: 16px; }}
  label {{ display: block; font-size: 13px; font-weight: 600; margin-bottom: 6px; }}
  input[type=range] {{ width: 100%; accent-color: #2563EB; }}
  select {{ width: 100%; padding: 8px; border-radius: 6px; border: 1px solid #D1D5DB; font-size: 13px; }}
  .alert {{ text-align: center; padding: 11px; border-radius: 8px; font-size: 13px; font-weight: 600; margin-bottom: 18px; }}
  .cards {{ display: grid; grid-template-columns: 1fr 1fr; gap: 18px; }}
  .card {{ border: 1px solid #D1D5DB; border-radius: 12px; padding: 22px; text-align: center; }}
  .card h2 {{ margin: 0 0 4px; font-size: 16px; }}
  .card .desc {{ font-size: 12px; color: #6B7280; margin-bottom: 18px; }}
  .price {{ font-size: 30px; font-weight: 700; margin: 12px 0; }}
  .metrics {{ font-size: 12px; color: #374151; }}
  .note {{ text-align: center; font-size: 11px; color: #6B7280; margin-top: 16px; }}
</style>
</head>
<body>
  <h1>Derin Regresyon Ağıyla Konut Fiyatı</h1>
  <div class="sub">TR Standartları • Klasik ML (Random Forest) vs. Derin Öğrenme (MLP)</div>

  <div class="panel">
    <div>
      <label id="gelirLbl">Aylık Hane Geliri: 120.000 ₺</label>
      <input type="range" id="gelir" min="30000" max="500000" step="5000" value="120000" oninput="guncelle()">
    </div>
    <div>
      <label id="nufusLbl">İlçe / Bölge Nüfusu: 750.000</label>
      <input type="range" id="nufus" min="100000" max="5000000" step="50000" value="750000" oninput="guncelle()">
    </div>
    <div>
      <label id="yasLbl">Bina Yaşı: 15 yıl (2011 yapımı)</label>
      <input type="range" id="yas" min="0" max="52" step="1" value="15" oninput="guncelle()">
    </div>
    <div>
      <label>Oda Tipi (TR Standartları)</label>
      <select id="oda" onchange="guncelle()">
        <option value="2.0">1+1 (Ort. 55–65 m²)</option>
        <option value="3.0">2+1 (Ort. 85–100 m²)</option>
        <option value="4.0" selected>3+1 (Ort. 120–145 m²)</option>
        <option value="5.0">4+1 (Ort. 160–200 m²)</option>
        <option value="6.5">5+1 ve üzeri (220+ m²)</option>
      </select>
    </div>
  </div>

  <div id="deprem" class="alert">Hesaplanıyor...</div>

  <div class="cards">
    <div class="card">
      <h2>Klasik ML — Random Forest</h2>
      <div class="desc">Karar ağaçları topluluğu • Ölçeklendirme gerektirmez</div>
      <div class="price" id="rfFiyat">...</div>
      <div class="metrics">{RF_METRIK}</div>
    </div>
    <div class="card">
      <h2>Derin Öğrenme — MLP Ağı</h2>
      <div class="desc">Yapay Sinir Ağı (64→32→16) • Ölçeklendirilmiş girdi</div>
      <div class="price" id="mlpFiyat">...</div>
      <div class="metrics">{MLP_METRIK}</div>
    </div>
  </div>

  <div class="note">Not: 1999 öncesi binalarda piyasa risk katsayısı (%15 indirim) uygulanır. Eğitim ve sunum amaçlıdır.</div>

<script>
function fmt(n) {{ return Math.round(n).toString().replace(/\\B(?=(\\d{{3}})+(?!\\d))/g, "."); }}
function guncelle() {{
  const gelir = Number(document.getElementById("gelir").value);
  const nufus = Number(document.getElementById("nufus").value);
  const yas = Number(document.getElementById("yas").value);
  const oda = Number(document.getElementById("oda").value);
  const yil = {MEVCUT_YIL} - yas;

  document.getElementById("gelirLbl").innerText = "Aylık Hane Geliri: " + fmt(gelir) + " ₺";
  document.getElementById("nufusLbl").innerText = "İlçe / Bölge Nüfusu: " + fmt(nufus);
  document.getElementById("yasLbl").innerText = "Bina Yaşı: " + yas + " yıl (" + yil + " yapımı)";

  fetch(`/tahmin?gelir=${{gelir}}&nufus=${{nufus}}&yas=${{yas}}&oda=${{oda}}`)
    .then(r => r.json())
    .then(d => {{
      document.getElementById("rfFiyat").innerText = fmt(d.rf) + " ₺";
      document.getElementById("mlpFiyat").innerText = fmt(d.mlp) + " ₺";
      const el = document.getElementById("deprem");
      el.innerText = d.deprem_text;
      el.style.background = d.deprem_bg;
      el.style.color = d.deprem_fg;
    }});
}}
guncelle();
</script>
</body>
</html>"""

@app.route("/")
def index():
    return HTML

@app.route("/tahmin")
def tahmin():
    gelir_tl = float(request.args.get("gelir", 120000))
    nufus = float(request.args.get("nufus", 750000))
    bina_yasi = int(request.args.get("yas", 15))
    oda_sayisi = float(request.args.get("oda", 4.0))
    yapim_yili = MEVCUT_YIL - bina_yasi

    if yapim_yili < DEPREM_YILI:
        deprem_text = f"⚠ Yapım Yılı: {yapim_yili} — 1999 DEPREMİ ÖNCESİ yapı (eski yönetmelik)"
        deprem_bg, deprem_fg, katsayi = "#FEE2E2", "#991B1B", 0.85
    elif yapim_yili == DEPREM_YILI:
        deprem_text = f"⚠ Yapım Yılı: {yapim_yili} — 1999 DEPREM YILI (ruhsat kontrolü önerilir)"
        deprem_bg, deprem_fg, katsayi = "#FEF3C7", "#92400E", 1.0
    else:
        deprem_text = f"✓ Yapım Yılı: {yapim_yili} — 1999 DEPREMİ SONRASI yapı (güncel yönetmelik dönemi)"
        deprem_bg, deprem_fg, katsayi = "#DCFCE7", "#166534", 1.0

    girdi = ORTALAMALAR.copy()
    girdi["MedInc"] = np.interp(gelir_tl, [30_000, 500_000], [GELIR_MIN, GELIR_MAX])
    girdi["Population"] = np.interp(nufus, [100_000, 5_000_000], [NUFUS_MIN, NUFUS_MAX])
    girdi["HouseAge"] = bina_yasi
    girdi["AveRooms"] = oda_sayisi

    df = pd.DataFrame([girdi])
    rf_tl = max(0, rf_model.predict(df)[0] * 100_000 * KUR_TL * katsayi)
    mlp_tl = max(0, mlp_model.predict(scaler.transform(df))[0] * 100_000 * KUR_TL * katsayi)

    return jsonify(rf=rf_tl, mlp=mlp_tl, deprem_text=deprem_text, deprem_bg=deprem_bg, deprem_fg=deprem_fg)

def start_server():
    app.run(port=5055, use_reloader=False)

if __name__ == "__main__":
    threading.Thread(target=start_server, daemon=True).start()
    time.sleep(2)
    webview.create_window("Derin Regresyon Ağıyla Konut Fiyatı", "http://127.0.0.1:5055", width=900, height=620)
    webview.start()