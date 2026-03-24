"""Global configuration parameters for the BIST100 portfolio optimization thesis."""

from pathlib import Path

# =============================================================================
# Backtest Parameters
# =============================================================================
BACKTEST_START = "2018-01-01"
BACKTEST_END = "2024-12-31"
LOOKBACK_DAYS = 252
REBALANCE_FREQ = "MS"  # Month-start pandas frequency
TOP_N_STOCKS = 30
TRANSACTION_COST_BPS = 15
MIN_HISTORY_DAYS = 126
RISK_FREE_RATE = 0.0
RANDOM_SEED = 42

# =============================================================================
# Directory Paths
# =============================================================================
ROOT_DIR = Path(__file__).parent.parent
DATA_DIR = ROOT_DIR / "data"
RESULTS_DIR = ROOT_DIR / "results"
CACHE_DIR = DATA_DIR / "cache"

# =============================================================================
# BIST100 Ticker Symbols (Yahoo Finance, .IS suffix)
# =============================================================================
BIST100_TICKERS = [
    # Banking & Finance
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
    "ENPAM.IS",   # Enpam (Emekli Sandığı)  # may not trade
    # Holding & Conglomerates
    "KCHOL.IS",   # Koç Holding
    "SAHOL.IS",   # Sabancı Holding
    "SISE.IS",    # Şişecam
    "TKFEN.IS",   # Tekfen Holding
    "DOHOL.IS",   # Doğan Holding
    "SOKM.IS",    # Şok Marketler
    "LOGO.IS",    # Logo Yazılım
    # Telecom & Technology
    "TCELL.IS",   # Turkcell
    "TTKOM.IS",   # Türk Telekom
    "ASELS.IS",   # Aselsan
    "HATEK.IS",   # Havelsan  # may not trade
    "NETAS.IS",   # Netaş
    "KAREL.IS",   # Karel Elektronik
    # Energy & Utilities
    "TUPRS.IS",   # Tüpraş
    "AKSEN.IS",   # Aksen Enerji
    "ZOREN.IS",   # Zorlu Enerji
    "AYEN.IS",    # Ayen Enerji
    "EREGL.IS",   # Ereğli Demir Çelik
    "AYGAZ.IS",   # Aygaz
    "ENKAI.IS",   # Enka İnşaat
    "GESAN.IS",   # Generali Sigorta  # may not trade
    # Aviation & Transportation
    "THYAO.IS",   # Turkish Airlines
    "PGSUS.IS",   # Pegasus
    "CLEBI.IS",   # Çelebi Hava Servisi
    "GUBRF.IS",   # Gübre Fabrikaları
    "MAVI.IS",    # Mavi Giyim
    # Retail & Consumer
    "BIMAS.IS",   # BİM Birleşik Mağazalar
    "MGROS.IS",   # Migros
    "ULKER.IS",   # Ülker Bisküvi
    "CCOLA.IS",   # Coca-Cola İçecek
    "AEFES.IS",   # Anadolu Efes
    "TATGD.IS",   # TAT Gıda
    "PRKME.IS",   # Park Elektrik  # may not trade
    # Automotive
    "FROTO.IS",   # Ford Otosan
    "TOASO.IS",   # Tofaş
    "DOAS.IS",    # Doğuş Otomotiv
    "OTKAR.IS",   # Otokar
    # Construction & Real Estate
    "TOASO.IS",   # duplicate guard — will be deduplicated
    "EKGYO.IS",   # Emlak Konut GYO
    "ISGYO.IS",   # İş GYO
    "ALKIM.IS",   # Alkim Kimya
    "AKCNS.IS",   # Akçansa Çimento
    "BOLUC.IS",   # Bolu Çimento
    "CIMSA.IS",   # Çimsa Çimento
    "ADANA.IS",   # Adana Çimento
    "AFYON.IS",   # Afyon Çimento
    "MRDIN.IS",   # Mardin Çimento  # may not trade
    # Chemicals & Industrials
    "PETKM.IS",   # Petkim
    "BRISA.IS",   # Brisa Bridgestone
    "ARCLK.IS",   # Arçelik
    "VESBE.IS",   # Vestel Beyaz Eşya
    "VESTL.IS",   # Vestel
    "BSOKE.IS",   # Batısöke Çimento  # may not trade
    "GOLTS.IS",   # Göltaş Çimento  # may not trade
    "ANACM.IS",   # Anadolu Cam
    "TRKCM.IS",   # Trakya Cam
    # Mining & Metals
    "KOZAL.IS",   # Koza Altın
    "KRDMD.IS",   # Kardemir D
    "IPEKE.IS",   # İpek Enerji  # may not trade
    "CCOLA.IS",   # duplicate guard
    # Media & Entertainment
    "DGAZZ.IS",   # Doğan Gazetecilik  # may not trade
    # Agriculture & Food
    "ALYAG.IS",   # Altınyağ Kombinaları  # may not trade
    "BANVT.IS",   # Banvit
    "TBORG.IS",   # Türk Tuborg
    "KENT.IS",    # Kent Gıda  # may not trade
    # Insurance
    "ANHYT.IS",   # Anadolu Hayat Emeklilik
    "AKGRT.IS",   # Aksigorta
    # Healthcare & Pharma
    "ECILC.IS",   # Eczacıbaşı İlaç
    "SELEC.IS",   # Selçuk Ecza  # may not trade
    "DEVA.IS",    # Deva Holding
    "MPARK.IS",   # MLP Sağlık
    # Other / Misc
    "KERVT.IS",   # Kerevitaş  # may not trade
    "KARSN.IS",   # Karsan Otomotiv
    "TURSG.IS",   # Türk Sigorta  # may not trade
    "SASA.IS",    # Sasa Polyester
    "ISDMR.IS",   # İskenderun Demir Çelik
    "CEMTS.IS",   # Çemtaş Çelik  # may not trade
    "SMART.IS",   # Smart Güneş Enerjisi  # may not trade
    "KONTR.IS",   # Kontrolmatik  # may not trade
    "ISDMR.IS",   # duplicate guard
    "OYAKC.IS",   # Oyak Çimento
]

# Deduplicate while preserving order
_seen = set()
BIST100_TICKERS = [t for t in BIST100_TICKERS if not (t in _seen or _seen.add(t))]
