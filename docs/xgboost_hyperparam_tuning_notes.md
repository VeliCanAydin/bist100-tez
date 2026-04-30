# XGBoost Hiperparametre Optimizasyonu — Çalışma Notları

**Tarih:** 2026-04-26
**Branch:** `feature/pycaret-hyperparam-tuning`
**Amaç:** `XGBHRPModel`'deki XGBoost bileşeninin sabit hiperparametrelerinin otomatik optimizasyonla iyileştirilip iyileştirilemeyeceğini araştırmak.

---

## 1. XGBoost Hiperparametreleri Nedir, Ne İşe Yararlar?

XGBoost (Extreme Gradient Boosting) ardışık olarak karar ağaçları büyüten bir gradyan artırma algoritmasıdır. Aşağıdaki parametreler modelin öğrenme davranışını ve overfitting eğilimini doğrudan kontrol eder.

### Ağaç Yapısını Kontrol Eden Parametreler

| Parametre | Ne yapar? | Yüksek değer | Düşük değer |
|---|---|---|---|
| **`n_estimators`** | Sıralı olarak büyütülen ağaç sayısı (boosting round) | Daha çok öğrenir, overfit riski artar, eğitim yavaşlar | Underfitting riski |
| **`max_depth`** | Her ağacın maksimum derinliği | Karmaşık etkileşimleri yakalar, overfit eğilimi yüksek | Daha basit, daha genelleyici model |
| **`min_child_weight`** | Bir yaprak düğümünde olması gereken minimum örnek ağırlığı toplamı | Bölünmeyi zorlaştırır → daha muhafazakar ağaçlar | Daha esnek, gürültü öğrenebilir |
| **`gamma`** (a.k.a. `min_split_loss`) | Bölünme yapmak için gereken minimum kayıp düşüşü | Sadece anlamlı bölünmeler kabul edilir → muhafazakar | Daha agresif bölünme |

### Öğrenme Hızı

| Parametre | Ne yapar? | Tipik aralık |
|---|---|---|
| **`learning_rate`** (η, eta) | Her yeni ağacın katkısının ölçeklendirilmesi. Düşük lr = küçük adımlarla öğrenme = daha çok ağaç gerekir ama daha kararlı | 0.01 – 0.30 |

> **Önemli ilişki:** `learning_rate` ↓ ile `n_estimators` ↑ birlikte kullanılır. Düşük lr ile çok ağaç, "küçük adımlarla emin yürüme"dir.

### Stokastiklik / Bagging

| Parametre | Ne yapar? |
|---|---|
| **`subsample`** | Her ağaç için kullanılan eğitim örneklerinin oranı (0.6-1.0). Random forest tarzı çeşitlilik ekler |
| **`colsample_bytree`** | Her ağaç için kullanılan özelliklerin oranı. Aşırı uydurmayı azaltır |
| **`colsample_bylevel`** | Her seviye için özellik alt-örneklemesi |

Bunlar bir tür "gürültüye karşı sağlamlık" sağlar: model her seferinde verinin/özelliklerin farklı bir kısmını gördüğü için tek bir paterne aşırı uyduramaz.

### Regularizasyon (Aşırı Uydurma Cezası)

| Parametre | Ne yapar? |
|---|---|
| **`reg_alpha`** (α) | Yaprak ağırlıkları üzerinde **L1 (Lasso)** cezası — bazı yaprakları sıfıra çeker, seyrek/sade modeller üretir |
| **`reg_lambda`** (λ) | Yaprak ağırlıkları üzerinde **L2 (Ridge)** cezası — büyük ağırlıkları yumuşatır, daha pürüzsüz tahminler |

### Erken Durdurma

| Parametre | Ne yapar? |
|---|---|
| **`early_stopping_rounds`** | Doğrulama metriği N tur boyunca iyileşmediyse eğitim durur. Aşırı uydurmaya karşı **runtime garantili kalkan** |

---

## 2. Bu Projedeki Mevcut Sabit Parametreler

`src/models/xgb_hrp.py` içinde elle seçilmiş, kasıtlı olarak muhafazakar değerler:

```python
self._xgb_params = dict(
    n_estimators=200,        # Orta — early stopping sayesinde fazla risk yok
    max_depth=4,             # Sığ ağaçlar — overfit'e karşı
    learning_rate=0.05,      # Düşük — kararlı öğrenme
    subsample=0.8,           # %20 örnekleme gürültüsü
    colsample_bytree=0.8,    # %20 özellik örneklemesi
    min_child_weight=5,      # Yaprakta en az 5 örnek
    reg_alpha=0.1,           # Hafif L1
    reg_lambda=1.0,          # Standart L2
    random_state=42,         # Tekrarlanabilirlik
)
# + early_stopping_rounds=20 ayrıca geçirilir
```

**Felsefe:** "200 ağacı 0.05 lr ile yavaşça eğit, %80 örneklemeyle gürültüye karşı sağlamlaştır, hafif regularizasyonla yaprakları pürüzsüzleştir." Lopez de Prado'nun finansal ML önerileriyle uyumlu.

---

## 3. Bu Session'da Yapılanlar

### 3.1 Branch Oluşturuldu
```bash
git checkout -b feature/pycaret-hyperparam-tuning
```

### 3.2 PyCaret Denendi, Vazgeçildi
- **Sorun:** PyCaret 3.3.2 `pandas<2.2.0` gerektiriyor, projede pandas 2.3.3 + Python 3.14 var
- **Sonuç:** Optuna (TPE Bayesian optimizasyon) tercih edildi — modern Python ile uyumlu, akademik kullanımı yaygın

### 3.3 İki Yeni Model Eklendi

#### Model A: `XGBHRPOptunaModel` (`HRP_XGB_OPTUNA`)
- **Dosya:** `src/models/xgb_hrp_optuna.py`
- **Strateji:** İlk `get_weights()` çağrısında **bir kez** Optuna ile tune et, sonraki tüm rebalance'larda cache'lenen parametreleri kullan
- **Tuning yöntemi:** TPE sampler + 50 trial + `TimeSeriesSplit(5)` çapraz doğrulama, MAE minimize
- **Aranan 8 parametre:**
  | Parametre | Arama Aralığı |
  |---|---|
  | `n_estimators` | 100 – 500 |
  | `max_depth` | 2 – 6 |
  | `learning_rate` | 0.01 – 0.30 (log) |
  | `subsample` | 0.6 – 1.0 |
  | `colsample_bytree` | 0.6 – 1.0 |
  | `min_child_weight` | 1 – 10 |
  | `reg_alpha` | 1e-4 – 10 (log) |
  | `reg_lambda` | 1e-4 – 10 (log) |

#### Model B: `XGBHRPOptunaWFModel` (`HRP_XGB_OPTUNA_WF`)
- **Dosya:** `src/models/xgb_hrp_optuna_wf.py`
- **Strateji:** Walk-forward periyodik retuning — her **12 rebalance**'ta (yıllık) yeniden tune et
- **Sofistikasyon eksenleri:**
  1. Periyodik retuning → piyasa rejimi değişimine adapte
  2. `TimeSeriesSplit` her tuning içinde doğal olarak expanding-window CV yapar
  3. Her tuning farklı zaman penceresinin verisini görür
  4. Tuning geçmişi `results/reports/HRP_XGB_OPTUNA_WF_tuning_history.json` dosyasına yazılır
- **Akıllı fallback'ler:** Optuna hatası → sabit parametreler; XGBoost hatası → saf HRP

### 3.4 Test Dosyaları
- `tests/test_xgb_hrp_optuna.py` — 6 smoke test
- `tests/test_xgb_hrp_optuna_wf.py` — 7 smoke test (özellikle retune intervals'ı doğrular)

### 3.5 Backtest Çalıştırıldı (2018-2024 BIST100)

---

## 4. Sonuçlar — Karşılaştırmalı Tablo

| Metrik | HRP_XGB (sabit) | HRP_XGB_OPTUNA (tek-tune) | HRP_XGB_OPTUNA_WF (periyodik) |
|---|---|---|---|
| **CAGR** | **%66.84** | %64.14 | %64.41 |
| **Sharpe** | **2.136** | 2.070 | 2.076 |
| **Max Drawdown** | −33.43% | −33.32% | **−33.28%** |
| **Calmar** | **2.000** | 1.925 | 1.935 |
| **Sortino** | **1.868** | 1.817 | 1.821 |
| **Turnover** | 33.28% | 32.94% | **31.75%** |
| **Runtime** | ~30s | ~1 dk | ~8 dk |

**Şampiyon: Sabit parametreli orijinal model.** Otomatik optimizasyon hem tek-tune hem walk-forward varyantında geride kaldı.

### Geniş Bağlam (Tüm Modeller)

```
MPT_SR              CAGR=68.24%  Sharpe=1.910   ← yüksek getiri ama düşük Sharpe
HRP_XGB             CAGR=66.84%  Sharpe=2.136   ← en iyi getiri/risk dengesi
HRP_XGB_OPTUNA_WF   CAGR=64.41%  Sharpe=2.076
HRP_XGB_OPTUNA      CAGR=64.14%  Sharpe=2.070
EW                  CAGR=64.62%  Sharpe=1.986
HRP_BASE            CAGR=63.65%  Sharpe=2.096
HRP_LW              CAGR=63.46%  Sharpe=2.061
MPT_MV              CAGR=53.98%  Sharpe=2.060   ← düşük drawdown ama düşük getiri
```

---

## 5. Walk-Forward Tuning Geçmişi (HRP_XGB_OPTUNA_WF)

6 tuning olayı boyunca bulunan parametrelerdeki dramatik değişim, **piyasa rejimi sinyali** olarak okunabilir:

| # | Çağrı | Yıl | n_trees | depth | lr | subsample | colsample | min_child | α (L1) | λ (L2) | CV MAE |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 | 2 | 2018 | 489 | 6 | 0.043 | 0.66 | 0.61 | 3 | 0.0005 | 2.4 | 0.039 |
| 2 | 13 | 2019 | 126 | 6 | **0.011** | 1.00 | 0.67 | 8 | 0.49 | 0.001 | 0.154 |
| 3 | 25 | 2020 | 107 | **2** | 0.016 | 0.68 | 0.64 | 4 | 0.029 | 0.001 | 0.130 |
| 4 | 37 | 2021 | 438 | 5 | **0.286** | 0.99 | 0.87 | 3 | 0.007 | 0.001 | 0.123 |
| 5 | 49 | 2022 | 153 | 6 | 0.090 | 0.72 | 0.68 | 10 | 0.13 | **8.9** | 0.165 |
| 6 | 61 | 2023 | 447 | 6 | 0.150 | 0.90 | 0.82 | 3 | 0.014 | 0.017 | 0.115 |

**Sabit parametre referansı:** n=200, depth=4, lr=0.05, sub=0.8, col=0.8, min_child=5, α=0.1, λ=1.0

**Yorumlar:**
- **2019 (lr=0.011, n=126):** Ultra-muhafazakar — TL volatilitesinin en yüksek olduğu dönem
- **2020 (max_depth=2):** Aşırı sığ ağaçlar — kovid kaosunda model "hiçbir şey öğrenme" tercih ediyor
- **2021 (lr=0.286, n=438):** Agresif — kovid sonrası toparlanma sinyalleri daha güvenilir
- **2022 (λ=8.9):** Aşırı L2 — Türk piyasasındaki kriz gürültüsünü filtrelemek için
- **2023:** Dengeli, "normal" parametreler

---

## 6. Neden Otomatik Optimizasyon Kazanmadı?

Bu tezdeki **tartışmaya değer en önemli bulgu**. Olası sebepler:

### 6.1 MAE ≠ Portföy Getirisi
Optuna **tahmin doğruluğunu** (MAE) optimize ediyor. Ama HRP overlay'i sigmoid sıralaması kullanıyor — yani sadece **göreli sıralama** önemli. Mutlak hata düşük olabilir ama sıralama yanlış olabilir.

### 6.2 Aşırı Geniş Arama Uzayı
- `max_depth=6` ve `learning_rate=0.286` gibi agresif parametreler kısa-vadede iyi gözükür ama 21-günlük gürültülü hedefte overfit yapar
- Sabit parametreler `max_depth=4` ile zaten "muhafazakar bant"a kilitlenmiş — bu kısıtlama bir feature

### 6.3 Manuel Seçim Domain Expertise İçeriyordu
Lopez de Prado'nun finansal ML önerileri ve Marcos López de Prado'nun "Advances in Financial Machine Learning" kitabındaki uyarılar:
- Düşük learning rate
- Sığ ağaçlar
- Güçlü regularizasyon
- Erken durdurma

Bu kısıtlar **körü körüne arama**nın bulamayacağı önsel bilgilerdir.

### 6.4 Tek Pencere Tuning'inin Sınırı
- Tek-tune sürümü 2018'in penceresine optimize → 2019-2024'te genelleyemedi
- WF sürümü her yıl yeniden tune ediyor ama her tuning yine o anki 252 günlük penceredeki 5-fold CV ile sınırlı

### 6.5 Aşırı Uyumlu Hedef
21-günlük forward returns hedefi tek başına çok gürültülü. Optuna bu gürültüye uydurabiliyor; sabit parametreler buna karşı doğal bir bariyer kuruyor.

---

## 7. Tezde Vurgulanabilecek Noktalar

### Pozitif Bulgular
1. **Manuel domain-bilgili parametre seçimi**, finansal ML'de naif AutoML'i yenebilir
2. **Tuning geçmişi rejim değişimi göstergesi** olarak okunabilir — kendi başına analitik bir değer
3. Walk-forward yaklaşımı tek-tune'a göre **daha iyi drawdown** ve **daha düşük turnover** sağladı (marjinal de olsa)

### Sınırlamalar / Gelecek Çalışmalar
1. **Objective fonksiyonu değişikliği:** MAE yerine Spearman korelasyonu (sıralama doğruluğu) veya doğrudan Sharpe maximization
2. **Daha kısıtlı arama uzayı:** `max_depth=2-4`, `lr=0.01-0.10` gibi domain-bilgili sınırlar
3. **Walk-forward içinde walk-forward CV:** Daha uzun tarihsel pencere üzerinde nested CV
4. **Ensemble yaklaşımı:** Birden fazla tune edilmiş parametre setinin tahminlerinin ortalaması

---

## 8. Hocaya Anlatım Çerçevesi (Üç Cümle Özet)

> "XGBoost'un sabit hiperparametrelerini Optuna (Bayesian TPE) ile hem tek seferlik hem de walk-forward periyodik olarak optimize ettim. Sabit parametreler her iki varyantı da CAGR'de 2.4–2.7 puan ve Sharpe'da 0.06–0.07 farkla geçti. Bu, finansal ML'de domain-bilgili manuel kalibrasyonun naif AutoML'e üstünlüğüne dair güçlü bir gözlem; tuning geçmişi ayrıca piyasa rejimi değişimlerini görsel olarak ortaya koyuyor."

---

## 9. Dosya Haritası

| Yol | İçerik |
|---|---|
| `src/models/xgb_hrp.py` | Sabit parametreli orijinal model (referans) |
| `src/models/xgb_hrp_optuna.py` | Tek-tune Optuna varyantı |
| `src/models/xgb_hrp_optuna_wf.py` | Walk-forward periyodik retuning varyantı |
| `tests/test_xgb_hrp_optuna.py` | 6 smoke test |
| `tests/test_xgb_hrp_optuna_wf.py` | 7 smoke test |
| `results/reports/HRP_XGB_metrics.json` | Sabit model metrikleri |
| `results/reports/HRP_XGB_OPTUNA_metrics.json` | Tek-tune metrikleri |
| `results/reports/HRP_XGB_OPTUNA_WF_metrics.json` | WF metrikleri |
| `results/reports/HRP_XGB_OPTUNA_WF_tuning_history.json` | 6 tuning olayının kaydı |
| `requirements.txt` | `optuna>=4.0` eklendi |

---

## 10. Komut Şablonları

```bash
# Sadece WF modelini çalıştır (~8 dakika)
source bist100_venv/bin/activate
python main.py --models HRP_XGB_OPTUNA_WF --skip-download

# Üç XGB varyantını sırayla çalıştır (~10 dakika)
python main.py --models HRP_XGB HRP_XGB_OPTUNA HRP_XGB_OPTUNA_WF --skip-download

# Smoke testler
python -m pytest tests/test_xgb_hrp_optuna.py tests/test_xgb_hrp_optuna_wf.py -v
```
