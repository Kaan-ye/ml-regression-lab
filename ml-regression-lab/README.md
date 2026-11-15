# Housing Price Prediction — Understanding Linear Regression

California Housing veri setinde **baseline → basit regresyon → çoklu regresyon** adımlarıyla lineer regresyonu uçtan uca inceleyen, ardından aynı modeli **NumPy ile sıfırdan (gradient descent)** yeniden yazan bir öğrenme projesi.

> ⚠️ **Bu bir "ev fiyatı tahmin sistemi" değildir.** Veri setindeki her satır tek bir ev değil, 1990 ABD nüfus sayımındaki bir **blok grubudur**. Hedef, o gruptaki **medyan konut değeridir**. Sonuçlar bölge düzeyinde yorumlanmalıdır.

## Soru

1. Bölgenin medyan geliri, medyan konut değerini ne kadar açıklıyor?
2. Diğer değişkenleri eklemek tahmini ne kadar iyileştiriyor?

$$\hat{y} = b_0 + b_1 x \qquad \longrightarrow \qquad \hat{y} = b_0 + b_1 x_1 + \cdots + b_p x_p$$

Birden fazla değişken kullanmak modelin *lineer* olmasını değiştirmez.

## Veri

| | |
|---|---|
| Kaynak | [California Housing — `sklearn.datasets.fetch_california_housing`](https://scikit-learn.org/stable/modules/generated/sklearn.datasets.fetch_california_housing.html) (StatLib deposu) |
| Orijinal çalışma | Pace, R. K. & Barry, R. (1997). *Sparse Spatial Autoregressions.* Statistics & Probability Letters, 33(3), 291–297. |
| Boyut | 20.640 blok grubu, 8 girdi değişkeni |
| Hedef | `MedHouseVal` — medyan konut değeri (birim: **100.000 USD**), ≈ 5.0'te üstten kesilmiş |

| Değişken | Açıklama |
|---|---|
| `MedInc` | Blok grubundaki medyan gelir (10.000 USD) |
| `HouseAge` | Medyan konut yaşı |
| `AveRooms` / `AveBedrms` | Hane başına ortalama oda / yatak odası sayısı |
| `Population` | Blok grubu nüfusu |
| `AveOccup` | Hane başına ortalama kişi sayısı |
| `Latitude` / `Longitude` | Konum |

Veri repoya eklenmez; ilk çalıştırmada `data/` klasörüne indirilir. Verinin kullanım koşulları için kaynağa bakın — bu reponun kod lisansı veri için geçerli değildir.

## Yöntem

| Adım | Ne yapıldı | Nerede |
|---|---|---|
| Veri kontrolü | Tipler, eksikler, tekrarlar, değer aralıkları | `src/data.py`, `01_eda` |
| Veri bölme | %80 eğitim / %20 test, `random_state=42`, **en başta** | `src/data.py` |
| EDA | Yalnızca eğitim verisinde dağılımlar ve ilişkiler | `01_eda` |
| Baseline | Her gözlem için eğitim hedefinin ortalaması | `src/train.py` |
| Basit regresyon | Yalnızca `MedInc` | `src/train.py`, `02_linear_regression` |
| Çoklu regresyon | 8 değişken, `StandardScaler` + `LinearRegression` (Pipeline) | `src/train.py`, `02_linear_regression` |
| Model seçimi | Eğitim verisi içinde 5-fold CV | `src/train.py` |
| Değerlendirme | Test setinde bir kez: MAE, RMSE, R² | `src/evaluate.py` |
| Hata analizi | Gerçek–tahmin, residual grafikleri, değer aralığına göre residual | `src/evaluate.py`, `02_linear_regression` |
| Sıfırdan uygulama | MSE loss, gradient descent, learning rate, scaling, yakınsama | `src/gradient_descent.py`, `03_gradient_descent` |

**Data leakage önlemleri:** Ölçekleme gibi öğrenilen dönüşümler `Pipeline` içinde, yalnızca eğitim verisine (CV'de her eğitim katmanına) fit edilir. Test seti model/özellik seçiminde kullanılmaz.

## Sonuçlar

`python scripts/run_experiments.py` çalıştırıldığında `reports/metrics.csv` dosyası ve aşağıdaki grafikler üretilir. **Tabloyu kendi çalıştırmanın çıktısıyla doldur.**

| Model | CV MAE | CV RMSE | CV R² | Test MAE | Test RMSE | Test R² |
|---|---|---|---|---|---|---|
| Baseline (ortalama) | | | | | | |
| Basit regresyon (`MedInc`) | | | | | | |
| Çoklu regresyon (8 değişken) | | | | | | |

MAE ve RMSE hedefin biriminde (100.000 USD) yorumlanır: MAE = 0,50 → ortalama ≈ 50.000 USD sapma. R² negatif de olabilir (modelin baseline'dan kötü olduğu durum). Regresyonda "accuracy" kullanılmaz.

| | |
|---|---|
| ![Hedef dağılımı](reports/figures/01_target_distribution.png) | ![Basit regresyon](reports/figures/02_simple_regression.png) |
| ![Gerçek–tahmin](reports/figures/03_actual_vs_predicted.png) | ![Residual](reports/figures/04_residuals.png) |
| ![Model karşılaştırma](reports/figures/05_model_comparison.png) | ![Loss–iterasyon](reports/figures/06_gd_loss_curves.png) |

### Bulgular

<!-- Çalıştırdıktan sonra 3–5 madde yaz. Örnek başlıklar: -->
- **Baseline'a göre katkı:** …
- **Diğer değişkenlerin katkısı:** …
- **Sistematik hatalar:** Hedef 5.0'te kesildiği için yüksek değerli bölgelerde düşük tahmin; residual grafiğindeki desen …
- **Gradient descent:** Ölçeklenmiş veride ve uygun learning rate ile scikit-learn ile aynı katsayılara yakınsadı; ölçeklenmemiş veride …

### Sınırlamalar

- **Kesilmiş hedef:** 5.0 üstündeki değerler 5.0 olarak kaydedilmiş.
- **Doğrusal olmayan ilişkiler:** Konumun etkisi doğrusal değil; ham enlem/boylam bunu ancak kısmen yakalar.
- **Mekânsal yakınlık:** Rastgele bölmede komşu bölgeler hem eğitimde hem testte yer alabilir; skorlar *yeni bölgelere* genellemeyi olduğundan iyi gösterebilir.
- **Katsayı yorumu:** Büyük katsayı "en önemli değişken" demek değildir; ilişkili değişkenler (ör. `AveRooms`–`AveBedrms`) katsayıları etkiler. İlişki nedensellik değildir.
- **Zaman:** Veri 1990 nüfus sayımına aittir; güncel fiyatlar için kullanılamaz.

## Kurulum ve çalıştırma

```bash
git clone https://github.com/<kullanici-adi>/ml-regression-lab.git
cd ml-regression-lab

python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt

python scripts/run_experiments.py  # metrikler + 6 grafik
pytest                             # testler (veri indirmez)
jupyter lab                        # notebooks/ klasörü
```

Python 3.10+ gerekir.

## Repo yapısı

```
ml-regression-lab/
├── README.md
├── notebooks/
│   ├── 01_eda.ipynb                 # Veri inceleme ve görselleştirme
│   ├── 02_linear_regression.ipynb   # Baseline, basit ve çoklu regresyon, hata analizi
│   └── 03_gradient_descent.ipynb    # NumPy ile sıfırdan uygulama
├── src/
│   ├── data.py                      # Veri yükleme, kalite raporu, bölme
│   ├── train.py                     # Deney tanımları, CV, eğitim, katsayılar
│   ├── evaluate.py                  # Metrikler ve residual analizi
│   ├── gradient_descent.py          # Sıfırdan lineer regresyon
│   └── plots.py                     # Tüm grafikler
├── scripts/run_experiments.py       # Uçtan uca çalıştırma
├── reports/
│   ├── figures/                     # Üretilen grafikler
│   └── metrics.csv                  # Deneylerin karşılaştırmalı sonuçları
├── tests/                           # Regresyon kodunun doğrulama testleri
├── .github/workflows/tests.yml      # Her push'ta testleri çalıştırır
├── requirements.txt
├── .gitignore
└── LICENSE
```

## Yol haritası

Aynı veri bölmesi ve metriklerle her yeni modelin ne kazandırdığını göstermek:

- [x] Baseline, basit ve çoklu lineer regresyon
- [x] NumPy ile gradient descent
- [ ] Mekânsal bölme deneyi (yeni bölgelere genelleme)
- [ ] Ridge → Lasso
- [ ] Decision Tree → Random Forest → Gradient Boosting
- [ ] Sonuç dashboard'u

## Lisans

Kod [MIT lisansı](LICENSE) ile yayımlanmıştır. Veri seti bu lisansa dahil değildir; kaynak ve atıf için yukarıdaki **Veri** bölümüne bakın.
