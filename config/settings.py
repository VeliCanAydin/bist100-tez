"""BIST100 portföy optimizasyonu tezi için global yapılandırma parametreleri."""

from pathlib import Path

# =============================================================================
# Backtest Parametreleri
# =============================================================================
BACKTEST_START = "2018-01-01"
BACKTEST_END = "2024-12-31"
LOOKBACK_DAYS = 252
REBALANCE_FREQ = "MS"  # Ay başı pandas frekansı
TOP_N_STOCKS = 100
TRANSACTION_COST_BPS = 15
MIN_HISTORY_DAYS = 126
RISK_FREE_RATE = 0.0
RANDOM_SEED = 42

# =============================================================================
# Dizin Yolları
# =============================================================================
ROOT_DIR = Path(__file__).parent.parent
DATA_DIR = ROOT_DIR / "data"
RESULTS_DIR = ROOT_DIR / "results"
CACHE_DIR = DATA_DIR / "cache"

# =============================================================================
# BIST100 Ticker Sembolleri (Yahoo Finance, .IS eki)
# =============================================================================
BIST100_TICKERS = [
    # =========================================================================
    # Bankacılık ve Finans
    # =========================================================================
    "GARAN.IS",   # Garanti BBVA
    "AKBNK.IS",   # Akbank
    "ISCTR.IS",   # İş Bankası C
    "YKBNK.IS",   # Yapı Kredi
    "HALKB.IS",   # Halkbank
    "VAKBN.IS",   # VakıfBank
    "TSKB.IS",    # TSKB
    "ALBRK.IS",   # Albaraka Türk
    "QNBFB.IS",   # QNB Finansbank
    "SKBNK.IS",   # Şekerbank
    "ICBCT.IS",   # ICBC Turkey
    "ISMEN.IS",   # İş Yatırım Menkul
    # =========================================================================
    # Holding ve Konglomeratlar
    # =========================================================================
    "KCHOL.IS",   # Koç Holding
    "SAHOL.IS",   # Sabancı Holding
    "SISE.IS",    # Şişecam
    "TKFEN.IS",   # Tekfen Holding
    "DOHOL.IS",   # Doğan Holding
    "TAVHL.IS",   # TAV Havalimanları Holding
    "AGHOL.IS",   # AG Anadolu Grubu Holding
    "GLYHO.IS",   # Global Yatırım Holding
    "LOGO.IS",    # Logo Yazılım
    # =========================================================================
    # Telekomünikasyon ve Teknoloji
    # =========================================================================
    "TCELL.IS",   # Turkcell
    "TTKOM.IS",   # Türk Telekom
    "ASELS.IS",   # Aselsan
    "NETAS.IS",   # Netaş
    "KAREL.IS",   # Karel Elektronik
    "INDES.IS",   # İndeks Bilgisayar
    "HATEK.IS",   # Hateks
    "PENTA.IS",   # Penta Teknoloji
    "PAPIL.IS",   # Papilon Savunma
    # =========================================================================
    # Enerji ve Kamu Hizmetleri
    # =========================================================================
    "TUPRS.IS",   # Tüpraş
    "AKSEN.IS",   # Aksen Enerji
    "ZOREN.IS",   # Zorlu Enerji
    "AYEN.IS",    # Ayen Enerji
    "AYGAZ.IS",   # Aygaz
    "ENKAI.IS",   # Enka İnşaat
    "ENJSA.IS",   # Enerjisa Enerji
    "AYDEM.IS",   # Aydem Yenilenebilir Enerji
    "ODAS.IS",    # Odaş Elektrik
    # =========================================================================
    # Metaller, Madencilik ve Çelik
    # =========================================================================
    "EREGL.IS",   # Ereğli Demir Çelik
    "KRDMD.IS",   # Kardemir D
    "ISDMR.IS",   # İskenderun Demir Çelik
    "KOZAL.IS",   # Koza Altın
    "KOZAA.IS",   # Koza Anadolu Metal
    "IPEKE.IS",   # İpek Doğal Enerji
    "SARKY.IS",   # Sarkuysan
    # =========================================================================
    # Havacılık ve Taşımacılık
    # =========================================================================
    "THYAO.IS",   # Turkish Airlines
    "PGSUS.IS",   # Pegasus
    "CLEBI.IS",   # Çelebi Hava Servisi
    # =========================================================================
    # Perakende ve Tüketici
    # =========================================================================
    "BIMAS.IS",   # BİM Birleşik Mağazalar
    "MGROS.IS",   # Migros
    "SOKM.IS",    # Şok Marketler
    "ULKER.IS",   # Ülker Bisküvi
    "CCOLA.IS",   # Coca-Cola İçecek
    "AEFES.IS",   # Anadolu Efes
    "TATGD.IS",   # TAT Gıda
    "MAVI.IS",    # Mavi Giyim
    "YATAS.IS",   # Yataş
    "VAKKO.IS",   # Vakko Tekstil
    # =========================================================================
    # Tarım ve Gıda
    # =========================================================================
    "BANVT.IS",   # Banvit
    "TBORG.IS",   # Türk Tuborg
    "HEKTS.IS",   # Hektaş
    "GUBRF.IS",   # Gübre Fabrikaları
    "KENT.IS",    # Kent Gıda
    # =========================================================================
    # Otomotiv
    # =========================================================================
    "FROTO.IS",   # Ford Otosan
    "TOASO.IS",   # Tofaş
    "DOAS.IS",    # Doğuş Otomotiv
    "OTKAR.IS",   # Otokar
    "KARSN.IS",   # Karsan Otomotiv
    "TTRAK.IS",   # Türk Traktör
    # =========================================================================
    # İnşaat, Çimento ve Gayrimenkul
    # =========================================================================
    "EKGYO.IS",   # Emlak Konut GYO
    "ISGYO.IS",   # İş GYO
    "TRGYO.IS",   # Torunlar GYO
    "AKCNS.IS",   # Akçansa Çimento
    "CIMSA.IS",   # Çimsa Çimento
    "OYAKC.IS",   # Oyak Çimento
    "BOLUC.IS",   # Bolu Çimento
    "ADANA.IS",   # Adana Çimento
    "AFYON.IS",   # Afyon Çimento
    "BUCIM.IS",   # Bursa Çimento
    "BTCIM.IS",   # Batıçim
    "BSOKE.IS",   # Batısöke Çimento
    "GOLTS.IS",   # Göltaş Çimento
    "MRDIN.IS",   # Mardin Çimento
    # =========================================================================
    # Kimyasallar, Cam ve Sanayi
    # =========================================================================
    "PETKM.IS",   # Petkim
    "SASA.IS",    # Sasa Polyester
    "BRISA.IS",   # Brisa Bridgestone
    "ALKIM.IS",   # Alkim Kimya
    "ANACM.IS",   # Anadolu Cam
    "TRKCM.IS",   # Trakya Cam
    "KORDS.IS",   # Kordsa
    "EGEEN.IS",   # Ege Endüstri
    # =========================================================================
    # Beyaz Eşya ve Elektronik
    # =========================================================================
    "ARCLK.IS",   # Arçelik
    "VESBE.IS",   # Vestel Beyaz Eşya
    "VESTL.IS",   # Vestel
    # =========================================================================
    # Sigorta ve Emeklilik
    # =========================================================================
    "ANHYT.IS",   # Anadolu Hayat Emeklilik
    "AKGRT.IS",   # Aksigorta
    "TURSG.IS",   # Türkiye Sigorta
    # =========================================================================
    # Sağlık ve İlaç
    # =========================================================================
    "ECILC.IS",   # Eczacıbaşı İlaç
    "DEVA.IS",    # Deva Holding
    "MPARK.IS",   # MLP Sağlık
    "SELEC.IS",   # Selçuk Ecza
    # =========================================================================
    # Diğer / Çeşitli
    # =========================================================================
    "PRKME.IS",   # Park Elektrik
    "CEMTS.IS",   # Çemtaş Çelik
    "KONTR.IS",   # Kontrolmatik
    "ALFAS.IS",   # Alfa Solar Enerji
    "BERA.IS",    # Bera Holding
    "GENIL.IS",   # Gen İlaç
    "AKFGY.IS",   # Akfen GYO
    "KLRHO.IS",   # Kiler GYO
    "DGAZC.IS",   # Doğan Gazetecilik (yeni ticker)
    "ERBOS.IS",   # Erbosan
    "MRGYO.IS",   # Marti GYO
    "KUYAS.IS",   # Kuyumcukent
]

# Sırayı koruyarak tekrarlananları kaldır
_seen = set()
BIST100_TICKERS = [t for t in BIST100_TICKERS if not (t in _seen or _seen.add(t))]
