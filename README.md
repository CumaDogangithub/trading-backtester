# trading-backtester

Geçmiş fiyat verisi üzerinde hazır stratejileri deneyen, Python ile yazılmış küçük ama eksiksiz bir backtest motoru ve komut satırı aracı. Hareketli ortalama kesişimi, RSI ve Bollinger bantları stratejileriyle gelir; sonuçları Sharpe oranı, maksimum düşüş (max drawdown), CAGR, işlem listesi ve sermaye eğrisiyle raporlar.

> Bu proje eğitim ve araştırma amaçlıdır. Yatırım tavsiyesi değildir; geçmiş performans gelecekteki sonuçları göstermez.

## Özellikler

- **Veri:** OHLCV CSV dosyası okur. Sütun adları Türkçe (`Tarih, Açılış, Yüksek, Düşük, Kapanış, Hacim`) ya da İngilizce olabilir. Veri yoksa tekrarlanabilir sentetik fiyat serisi (geometrik Brown hareketi) üretir.
- **Göstergeler:** SMA, EMA, RSI (Wilder), Bollinger bantları, ATR, kesişim yardımcıları.
- **Stratejiler:** `ma_cross`, `rsi`, `bollinger` (ortalamaya dönüş ve kırılım modları). Hepsi isteğe bağlı kısa pozisyon destekler.
- **Motor:** Sinyal bir barın kapanışında üretilir, pozisyon bir sonraki bardan itibaren taşınır; ileriye bakma (look-ahead) hatası yoktur. Komisyon ve kayma (slippage) baz puan olarak her pozisyon değişiminde düşülür.
- **Metrikler:** Toplam getiri, al-tut karşılaştırması, CAGR, yıllık oynaklık, Sharpe, Sortino, maksimum düşüş ve süresi, Calmar, piyasada kalma oranı, işlem sayısı, kazanma oranı, kâr faktörü.
- **Optimizasyon:** Parametre ızgarası taraması; veriyi eğitim ve test diye bölerek en iyi parametreyi örneklem dışında da dener.
- **Çıktılar:** Terminal raporu, JSON, sermaye eğrisi CSV ve isteğe bağlı PNG grafik.

## Kurulum

```bash
python -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"        # grafik için: pip install -e ".[dev,plot]"
```

Python 3.10 ve üzeri gerekir.

## Hızlı başlangıç

```bash
# Hazır stratejiler ve varsayılan parametreleri
backtest strategies

# Sentetik veriyle MA kesişimi
backtest run -s ma_cross -p fast=20 -p slow=50 --trades 5

# Kendi verinizle, komisyon ve kayma dahil, kısa pozisyona izin vererek
backtest run -d veri.csv -s rsi -p window=10 --short \
    --commission-bps 10 --slippage-bps 5 --json rapor.json

# Örnek veri dosyası üret
backtest sample-data -o ornek.csv --periods 1000 --seed 3
```

Örnek çıktı (sentetik veri):

```
Strateji : ma_cross (fast=20, slow=50, kind=sma, allow_short=False)
Dönem    : 2020-01-01 → 2022-11-15 (750 bar)
Sermaye  : 10,000.00 → 6,680.47

Toplam getiri                      -33.20%
Al-tut getirisi                    -32.65%
Sharpe oranı                         -0.87
Maksimum düşüş                     -34.12%
İşlem sayısı                             8
...
```

## Parametre taraması

Değerleri virgülle ya da `başlangıç:bitiş:adım` aralığıyla verebilirsiniz. `--split 0.7` verinin ilk %70'inde en iyi parametreyi bulur, kalan %30'da dener:

```bash
backtest optimize -s ma_cross -g fast=5:30:5 -g slow=50,100,200 --split 0.7 --metric sharpe
```

Geçersiz kombinasyonlar (örneğin `fast >= slow`) atlanır. Sonuç tablosu seçilen metriğe göre sıralanır.

## CSV biçimi

```
Tarih,Açılış,Yüksek,Düşük,Kapanış,Hacim
2024-01-02,100.5,102.0,99.8,101.2,150000
```

`date/open/high/low/close/volume` de kabul edilir; hacim isteğe bağlıdır. Tarihler sıralanır, tekrar eden satırlar ve boş kapanışlar atılır, `high < low` gibi tutarsız mumlar hata verir.

## Hesaplama notları

- **Getiri:** `pozisyon(t-1) × fiyat_getirisi(t)`. Pozisyon 1 (uzun), 0 (nakit) veya -1 (kısa) olur.
- **Maliyet:** Pozisyon değişimi kadar `(komisyon + kayma) / 10.000` düşülür; uzundan kısaya geçiş iki birimlik değişimdir.
- **Sharpe:** `ortalama(fazla getiri) / std(getiri) × √yıllık_bar`. Risksiz faiz yıllık verilir ve bar başına çevrilir. Türk lirası varlıklarda `--risk-free 0.4` gibi bir değer daha anlamlı sonuç verir.
- **Maksimum düşüş:** Sermaye eğrisinin önceki zirvesinden en büyük yüzde kayıp.
- **Yıllık bar sayısı:** Varsayılan 252 (borsa günleri). Kripto için `--periods-per-year 365`, saatlik veri için uygun değeri verin.

## Kendi stratejinizi eklemek

```python
from backtester.strategies import Strategy, positions_from_signals, register
from backtester.indicators import ema


@register
class EmaTrend(Strategy):
    name = "ema_trend"
    description = "Kapanış EMA'nın üstündeyse uzun."
    PARAMS = {"window": 50}

    def generate_positions(self, df):
        above = df["close"] > ema(df["close"], self.window)
        return above.astype(float)
```

Modülü içe aktardığınızda strateji `backtest strategies` listesinde görünür. Giriş ve çıkış sinyallerinden pozisyon üretmek için `positions_from_signals` yardımcısını kullanabilirsiniz.

## Proje yapısı

```
src/backtester/
  data.py          CSV okuma, doğrulama, sentetik veri
  indicators.py    teknik göstergeler
  strategies/      strateji tabanı ve hazır stratejiler
  engine.py        backtest motoru
  trades.py        pozisyonlardan işlem listesi
  metrics.py       performans metrikleri
  report.py        terminal, JSON, CSV ve grafik çıktıları
  optimize.py      parametre ızgarası ve eğitim/test bölmesi
  cli.py           komut satırı arayüzü
tests/             pytest testleri
```

## Testler

```bash
pytest -q
```

Testler motorun ileriye bakmadığını, maliyetlerin doğru düşüldüğünü, işlem getirilerinin toplam getiriyle tutarlı olduğunu ve metriklerin bilinen değerleri verdiğini kontrol eder.
