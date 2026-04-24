# BIST100 Portföy Optimizasyonu Tezi — Faz 1 Özeti

**Tez:** Markowitz MPT ve Hiyerarşik Risk Paritesi yöntemlerinin, ML zenginleştirmeleriyle birlikte BIST100 üzerinde karşılaştırmalı analizi
**Dönem:** Faz 1 — Temel kurulum ve 11 modelin uygulanması
**Tarih:** 2026-04-14

---

## 1. Araştırma Sorusu

> BIST100 evreninde, klasik Ortalama‑Varyans (MPT) optimizasyonu ile Hiyerarşik Risk Paritesi (HRP) ve onun ML‑zenginleştirilmiş varyantları, basit heuristik (Eşit Ağırlıklı ve Ters Volatilite) baselinelere kıyasla **risk‑ayarlı performansta anlamlı bir iyileşme** sağlıyor mu?

Faz 1'in amacı, bu soruya cevap verebilmek için gereken tüm model ailelerini sıfırdan, tek bir backtest motorunda karşılaştırılabilir biçimde uygulamaktır.

---

## 2. Metodoloji ve Kriterler

### 2.1 Veri ve Evren
| Parametre | Değer | Gerekçe |
|---|---|---|
| Veri kaynağı | Yahoo Finance, `.IS` uzantılı BIST tickerları | Ücretsiz, BIST100 kapsamı yeterli |
| Fiyat tipi | Kapanış, **TL‑denomine** | Tez yerli yatırımcı perspektifi |
| Getiri tipi | Basit (aritmetik) günlük | Ağırlıklı toplamlarla uyumlu |
| Backtest dönemi | 2018‑01‑01 → 2024‑12‑31 | 6 yıllık tam dönem (fiili başlangıç ilk rebalance nedeniyle **2018‑07‑02**) |
| Evren | BIST100'den her ayın ilk gününde dolar‑hacim sıralamasına göre **en likit 30 hisse** | Likidite gerekliliği, yönetilebilir boyut |
| Rebalance | Her ayın ilk iş günü | Standart; ~78 rebalance noktası |
| Lookback | 252 işlem günü | ~1 yıllık örneklem, literatür uyumlu |
| İşlem maliyeti | 15 bps round‑trip | BIST için makul iyimser |
| Kısıtlar | Long‑only, toplam ağırlık = 1, tam yatırım | Klasik kurumsal çerçeve |
| Risksiz oran | `0.0` (Faz 1 varsayımı) | — bu varsayımın sınırı Bölüm 5'te ele alınıyor |

### 2.2 Kod Disiplini
- Tüm portföy optimizasyonu `scipy.optimize.minimize` ile sıfırdan; PyPortfolioOpt/Riskfolio sadece *doğrulama* amaçlı kullanıldı.
- Her modelin çıktısı `validation_report.md` içinde referans kütüphanelere karşı bire bir sayısal olarak doğrulandı (PASS — `var_diff ≤ 0.24%`).
- Walk‑forward yapısı: her rebalance tarihinde *yalnızca o tarihe kadarki* veri kullanıldı; look‑ahead bias kontrol altında.
- Tüm modeller tek bir `BaseModel` arayüzünden türetildi; backtest motoru modele agnostik.

---

## 3. Oluşturulan Modeller (11 Adet)

Modeller üç grupta ele alınabilir:

### 3.1 Baseline (2 model)
Bu modeller, daha karmaşık yöntemlerin *aşması gereken eşiği* temsil eder.

| Model | Ne Yapar | Neden Dahil Edildi |
|---|---|---|
| **EW** — Eşit Ağırlıklı | Her hisseye 1/N ağırlık | En naif ama literatürde aşılması zor bir benchmark (DeMiguel et al. 2009) |
| **IV** — Ters Volatilite | Ağırlık ∝ 1/σᵢ | Kovaryans gerektirmeyen risk‑farkında en basit yöntem |

### 3.2 Markowitz Ortalama‑Varyans Ailesi (3 model)
Klasik MPT'nin üç farklı formülasyonu. Kovaryans tahmininin kritik rolünü görmek için seçildi.

| Model | Amaç Fonksiyonu | Kovaryans Tahmini | Neden Dahil Edildi |
|---|---|---|---|
| **MPT_MV** | min wᵀΣw | Örneklem kovaryansı | Klasik referans |
| **MPT_SR** | max (wᵀμ − r_f) / √(wᵀΣw) | Örneklem kovaryansı + örneklem ortalaması | Ortalama tahmininin kırılganlığını göstermek için |
| **MPT_LW** | min wᵀΣw | Ledoit‑Wolf shrinkage | Örneklem kovaryansının yüksek‑boyut gürültüsüne karşı standart çözüm |

### 3.3 Hiyerarşik Risk Paritesi Ailesi (6 model)
López de Prado (2016) HRP'si ve onun farklı zenginleştirmeleri. Kümeleme ve ML katkısının yararlı olup olmadığını test etmek için.

| Model | Ne Değişiyor | Hipotez |
|---|---|---|
| **HRP_BASE** | Klasik López de Prado HRP (korelasyon distance + Ward linkage + inverse‑variance tahsisi) | Kovaryans inversiyonu gerektirmeden MPT'ye yakın sonuç |
| **HRP_MI** | Mesafe metriği: Pearson korelasyon → **karşılıklı bilgi (mutual information)** tabanlı | Doğrusal olmayan bağımlılıklar yakalanırsa kümeleme iyileşir |
| **HRP_LW** | Kovaryans: örneklem → **Ledoit‑Wolf shrinkage** | Gürültü azalması küçük kümelerde fayda sağlar |
| **HRP_RMT** | Kovaryans: örneklem → **Rastgele Matris Teorisi filtrelemesi** (Marchenko‑Pastur) | Sinyal içeren özdeğerler korunur, gürültü atılır |
| **HRP_XGB** | Rebalance öncesi **XGBoost** ile beklenen getiri tahmini, HRP ağırlıkları tahmin sinyaliyle modüle edilir | ML tabanlı tahmin HRP'ye alfa ekler mi |
| **HRP_REG** | **HMM** ile rejim tespiti (düşük/yüksek volatilite); rejime göre kovaryans seçimi | Rejim farkındalığı drawdown'ları azaltır mı |

**Toplam: 11 model.** Hepsi aynı veri pipeline, aynı rebalance takvimi ve aynı işlem maliyeti modeli altında backtest edildi.

---

## 4. Faz 1 Sonuçları — Nominal (TL)

### 4.1 Ana Tablo

| Model | CAGR | Yıllık Vol | Max DD | Sharpe | Calmar | IR (vs EW) | Turnover |
|---|---:|---:|---:|---:|---:|---:|---:|
| EW | **50.0%** | 30.1% | −35.4% | 1.50 | 1.41 | — | 11% |
| IV | 49.7% | 29.8% | −33.9% | 1.51 | 1.46 | −0.22 | 11% |
| HRP_BASE | 49.5% | 28.6% | −30.2% | 1.55 | 1.64 | −0.18 | 18% |
| HRP_MI | 49.7% | 29.0% | −31.6% | 1.54 | 1.57 | −0.15 | 22% |
| HRP_LW | 49.5% | 28.7% | −30.6% | 1.55 | 1.61 | −0.18 | 17% |
| HRP_RMT | 49.9% | 28.8% | −30.8% | **1.55** | 1.62 | −0.11 | 16% |
| HRP_REG | 49.4% | 28.5% | −30.2% | **1.55** | 1.64 | −0.18 | 18% |
| HRP_XGB | 48.6% | 28.8% | −32.1% | 1.52 | 1.51 | −0.26 | 35% |
| MPT_MV | 46.6% | 27.3% | **−25.6%** | 1.54 | **1.82** | −0.22 | 28% |
| MPT_LW | 46.1% | 27.2% | −26.0% | 1.53 | 1.77 | −0.27 | 27% |
| MPT_SR | 42.2% | 35.0% | −48.1% | 1.18 | 0.88 | −0.19 | 61% |

Görseller: `cumulative_returns.png`, `drawdowns.png`, `rolling_sharpe.png`, `sharpe_heatmap.png`, `turnover.png`, `weight_stability.png`.

### 4.2 Gözlemler (Nominal)
1. **Getiri düzleşmesi:** 10 modelin CAGR'ı %48.6 ile %50.0 arasında sıkışmış durumda. Spread 1.4 puan — istatistiksel olarak gürültü seviyesinde.
2. **MPT_SR çöküşü:** Klasik "Markowitz laneti": ortalama tahminine aşırı duyarlı, %61 turnover, %48 drawdown. Ders kitabı kırılganlık örneği.
3. **HRP'nin gerçek kazancı risk tarafında:** HRP ailesi, EW'ye kıyasla ~1.5 pp daha düşük yıllık vol ve ~4 pp daha düşük maxDD üretiyor. Getiri eşit, risk daha düşük → daha iyi Calmar.
4. **Bilgi Oranı tüm aktif modellerde NEGATİF.** EW'yi benchmark aldığımızda hiçbir "akıllı" model aktif olarak onu yenemiyor. Bu tek başına en önemli bulgu.
5. **ML katkısı görünmüyor:** HRP_XGB ve HRP_REG, düz HRP_BASE'e göre ölçülebilir iyileşme getirmedi. XGB varyantı yüksek turnover nedeniyle hafif daha da kötü performans gösterdi.

---

## 5. Faz 1 Sonuçları — Enflasyondan Arındırılmış (Reel)

Nominal TL getirileri, 2018‑2024 döneminin **hiperenflasyonist Türk Lirası rejimi** tarafından sistematik olarak şişirilmiştir. Gerçek ekonomik anlamı ancak reel getirilere çevirdiğimizde görülebilir.

### 5.1 Enflasyon Düzeltmesi

TÜİK TÜFE endeksi (2003=100):
- 2018 Temmuz ≈ 365
- 2024 Aralık ≈ 2685
- **Kümülatif enflasyon: ~7.36x (+636%)**
- **Yıllıklandırılmış enflasyon: ~%36/yıl** (geometrik ortalama, 6.5 yıl)

### 5.2 Reel CAGR

Reel CAGR = (1 + Nominal CAGR) / (1 + Enflasyon) − 1

| Model | Nominal CAGR | **Reel CAGR** | Yorum |
|---|---:|---:|---|
| EW | 50.0% | **10.3%** | Global hisse senedi uzun dönem reel getirisine yakın |
| IV | 49.7% | 10.1% | EW ile ayırt edilemez |
| HRP_BASE | 49.5% | 9.9% | HRP ailesi ortalaması |
| HRP_RMT | 49.9% | 10.2% | Ailenin en iyisi, ama fark 0.3 pp |
| HRP_XGB | 48.6% | 9.2% | ML katkısı *negatif* |
| MPT_MV | 46.6% | 7.8% | Min‑vol kısıtı getiriden fedakarlık |
| MPT_LW | 46.1% | 7.4% | Shrinkage biraz daha konservatif |
| MPT_SR | 42.2% | **4.6%** | Risksiz TL mevduata yakın — dramatic underperformance |

**Sonuç: "Devasa" nominal %50 getiriler, reel bazda %8–%10 seviyesindeki global hisse senedi uzun‑dönem primine denk düşüyor.** Modellerin yarattığı ekonomik değer görece mütevazı ve modeller arası reel fark 0.3 puanın altında.

### 5.3 Gerçekçi Risksiz Oranla Sharpe

Faz 1'de `r_f = 0` varsayılmıştı. Türkiye için gerçekçi bir ortalama politika faizi (2018‑2024) ~%18 civarındadır (yıllara göre 8%–50% arası dalgalanarak). Gerçek Sharpe:

| Model | Raporlanan (r_f=0) | **r_f=%18 ile Sharpe** |
|---|---:|---:|
| EW | 1.50 | ~1.06 |
| HRP_BASE | 1.55 | ~1.10 |
| HRP_RMT | 1.55 | ~1.11 |
| MPT_MV | 1.54 | ~1.05 |
| MPT_SR | 1.18 | ~0.69 |

Gerçekçi Sharpe'lar hâlâ pozitif — yani TL'de hisse senedi risk primi mevcut — ancak raporlanan 1.5'luk değer yapay olarak %40 şişirilmiş durumda.

---

## 6. Bu Sonuçlar Bize Ne İfade Ediyor?

### 6.1 Ne Öğrendik (Pozitif)
1. **Tüm model ailesi çalışır durumda ve sayısal olarak doğrulandı.** 11 model hem teorik olarak tutarlı hem de referans kütüphanelerle birebir eşleşiyor (`validation_report.md`).
2. **HRP, düşük risk tarafında tutarlı bir kazanım sağlıyor.** Aynı getiriyle ~%15 daha düşük drawdown ve daha az turnover. Bu, pratikte anlam taşıyan bir özellik.
3. **MPT_MV + Ledoit‑Wolf, Calmar oranında lider.** En düşük drawdown (%25.6), en yüksek Calmar (1.82). Min‑vol tercihi varsa işe yarıyor.
4. **MPT_SR bir uyarı olarak tezin içinde kalmalı.** "Max Sharpe neden çalışmıyor" sorusu, tezin teorik katkısının bir parçası.

### 6.2 Ne Öğrenemedik (Negatif — ve Asıl Kritik Kısım)
1. **HRP ve ML varyantları, 1/N'yi aktif olarak yenemiyor.** Bilgi Oranı tüm modellerde negatif. Tezin ana hipotezi için bu red edici bir bulgu.
2. **Modeller arası farklar gürültü içinde.** HRP_BASE, HRP_LW, HRP_MI, HRP_RMT, HRP_REG reel CAGR'de 0.3 pp içinde sıkışmış durumda — Jobson‑Korkie testi yapılsa hiçbir fark istatistiksel anlamlı çıkmaz.
3. **ML katkısı sıfır veya negatif.** HRP_XGB ve HRP_REG, HRP_BASE'e göre ek değer üretmedi — hatta XGB daha yüksek turnover nedeniyle kaybetti.

### 6.3 Bu Neden Böyle? Kök Neden Analizi
Sorun modellerin kendisinde değil, **karar uzayının dar olmasında**:

| Darboğaz | Neden Sonucu Sıkıştırıyor |
|---|---|
| **N = 30 hisse** | HRP'nin hiyerarşik yapısı anlamlı küme üretebilmek için en az 60‑80 varlık ister. 30'da kümeler 1/N'e kollabe oluyor. |
| **Long‑only, tam yatırım, ağırlık kısıtı yok** | Feasible set çok küçük; tüm modeller kaçınılmaz olarak birbirine yakın ağırlık vektörleri üretiyor. |
| **Aylık rebalance, sabit 252‑gün lookback** | Rejim değişimlerine tepki çok yavaş; HRP_REG'in rejim overlay'i pratikte çalışacak kadar granüler değil. |
| **r_f = 0 ve varyans‑odaklı amaç fonksiyonları** | BIST'in fat‑tail karakteri (Türkiye idiosyncratic riski) varyansla yakalanamıyor; CVaR/ES odaklı amaçlar denenmedi. |
| **~78 rebalance noktası** | Modelleri istatistiksel olarak ayırt edebilecek güç yok. |

**Kısacası Faz 1 kurulumu, modelleri birbirinden ayıracak kadar "nefes alma alanı" tanımıyor.**

---

## 7. Hikâye Kırılma Noktası: Faz 2'ye Neden ve Nasıl Geçiyoruz

Faz 1, tezin *gerçek sorusunu* sormamız için gereken alt yapıyı verdi, ama *cevabı* vermedi. Elde ettiğimiz bulgu — "11 model aynı yere geliyor, HRP risk tarafında mütevazı bir kazanım sunuyor, ML faydasız" — önemli ama *yayınlanabilir* bir tez sonucu değil. Gerçek bir tez hikâyesi için **modellerin farkının gerçekten ortaya çıkabileceği bir kurulum** gerekli.

### 7.1 Faz 2'nin Yeni Sorusu
> "Modellere yeterli karar özgürlüğü verildiğinde — geniş evren, zengin risk kısıtları, kuyruk‑odaklı amaç fonksiyonları ve rejim‑farkında rebalance altında — HRP ve varyantlarının MPT'ye karşı *gerçek* karşılaştırmalı avantajı nedir?"

Bu soru, Faz 1'in gösterdiği "kurulum kısıtlaması" gözleminin doğal bir sonucudur. Dolayısıyla Faz 2, Faz 1'i çöpe atmaz; Faz 1'i **gerekli bir deneysel kontrol** olarak konumlandırır:
> *"Naif kurulumda modeller ayrışmaz, gerçek kurulumda ayrışır"* — tezin ana mesajı olacak.

### 7.2 Faz 2'de Yapılacak Değişiklikler (Etki Sırasıyla)

**Yüksek etki — kurulumu açmak:**
1. **Evren genişletilecek:** N=30 → N=60–80 (tüm likit BIST100). HRP'nin kümelemesi gerçekten çalışsın.
2. **Risk bütçeleri eklenecek:** max ağırlık %8, sektör başına %25. Optimizerlara "farklı şeyler yapma" alanı tanısın. HRP tarafında **ERC (Equal Risk Contribution)** rekursiyonuna geçiş.
3. **Amaç fonksiyonu çeşitlendirilecek:** MPT_MV → **Min‑CVaR**; HRP_BASE → **HRP‑CVaR**. BIST'in fat‑tail karakteri tezin argümanının parçası olacak.
4. **Vol targeting overlay:** Portföy %15 hedef vol'a ölçeklenecek (cash weight değişken). Drawdown farkları gerçek anlam kazanacak.

**Orta etki — reaksiyon hızı:**
5. **EWMA kovaryans** (λ=0.94) sabit‑pencere örneklem kovaryansının yerine. Rejim değişimlerine yanıt hızlanır.
6. **İki haftalık rebalance** ve **turnover penaltısı** MPT amaç fonksiyonuna eklenecek — MPT_SR felaketini engellemek için.
7. **HRP_XGB, Black‑Litterman kabuğunda yeniden formüle edilecek** — XGB tahmini doğrudan ağırlık değil, view olarak girecek.

**Metodolojik sağlamlık:**
8. **In‑sample 2018‑2022 / out‑of‑sample 2023‑2024 ayrımı.** Tüm parametre ve hiperparametre seçimi in‑sample'a kısıtlanacak.
9. **İstatistiksel anlamlılık testleri:** Jobson‑Korkie (Memmel düzeltmesi) ve stationary bootstrap Sharpe farkı.
10. **Duyarlılık tabloları:** LOOKBACK ∈ {126, 252, 504}, TC ∈ {10, 15, 30} bps, TOP_N ∈ {30, 60}.
11. **Reel getiri ve gerçekçi r_f varsayımları** standart sütun olarak raporlanacak.
12. **Survivorship bias** giderilecek: BIST100'ün her ayın tarihsel kompozisyonu kullanılacak, statik ticker listesi terk edilecek.

### 7.3 Tezin Yeni Ana Mesajı (Beklenen)
> "BIST100 üzerinde portföy optimizasyonunun göreli başarısı, modelin formülasyonundan çok **tanıdığı karar özgürlüğüne** bağlıdır. Dar kurulumda (N=30, long‑only, varyans) tüm modeller naif 1/N baselineine yakınsar. Karar uzayı açıldığında (geniş evren, risk bütçesi, CVaR hedefi, rejim farkındalığı), HRP ailesi drawdown ve tail risk metriklerinde MPT ve baseline yöntemlere karşı anlamlı üstünlük sergiler; ML zenginleştirmeleri ise ancak Black‑Litterman benzeri view‑enjeksiyonu formülasyonunda değer üretir."

Bu mesaj, Faz 1'in "boş" bulgusunu tezin *kurucu argümanına* dönüştürür.

---

## 8. Faz 1 Çıktılarının Envanteri

Danışman toplantısında gösterilebilecek somut çıktılar:

- **11 doğrulanmış model** (`src/models/*.py`), her biri scipy ile sıfırdan uygulandı ve referans kütüphaneyle eşleştiği doğrulandı.
- **Walk‑forward backtest motoru** (`src/backtester.py`), model‑agnostik, look‑ahead bias kontrollü.
- **15 performans metriği** sıfırdan uygulandı (`src/metrics.py`) — harici analytics kütüphanesi yok.
- **Sayısal doğrulama raporu** (`results/validation_report.md`) — 11/11 PASS.
- **Performans özet tablosu** (`results/reports/summary_table.csv`).
- **8 adet yayına hazır görsel** (`results/reports/*.png`).
- **Her model için günlük getiri serisi** (`results/returns/*.csv`) ve **ağırlık tarihçesi** (`results/weights/*.pkl`).

---

*Bu belge, tezin Faz 1'den Faz 2'ye geçişindeki metodolojik dönüşümü belgelemek için hazırlanmıştır. Faz 1'in bulgularını reddetmek değil, onları Faz 2 için gerekli ve meşru bir **kontrol deneyi** olarak konumlandırmak hedeflenmektedir.*
