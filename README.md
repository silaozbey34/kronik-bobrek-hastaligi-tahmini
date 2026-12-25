# Kronik Böbrek Hastalığı Tahmin Sistemi

Klinik değerlerden kronik böbrek hastalığı (KBH) riskini tahmin eden, beş makine öğrenmesi modelini karşılaştıran Streamlit uygulaması.

> Bu proje eğitim amaçlıdır. Sonuçları teşhis değildir ve tıbbi karar için kullanılmamalıdır.

![Tek hasta tahmini ekranı](images/tek-hasta-tahmini.png)

## Özellikler

- Beş modeli çapraz doğrulamayla karşılaştırır, F1 puanı en yüksek olanı seçer
- Tek hasta için tahmin, olasılık yüzdesi ve risk seviyesi (düşük, orta, yüksek) verir
- ROC eğrisi, karışıklık matrisi ve metrik grafiklerini gösterir
- Eksik değer doldurma, ölçekleme ve aykırı değer kırpma ayarları sunar

## Sonuçlar

3 katlı çapraz doğrulama, 397 kayıt, 24 özellik:

| Model | Accuracy | Precision | Recall | F1 |
|---|---|---|---|---|
| **Random Forest** | 0,990 | 0,988 | 0,996 | **0,992** |
| Lojistik Regresyon | 0,990 | 1,000 | 0,984 | 0,992 |
| SVM (RBF) | 0,990 | 1,000 | 0,984 | 0,992 |
| Gradient Boosting | 0,982 | 0,980 | 0,992 | 0,986 |
| KNN | 0,967 | 1,000 | 0,948 | 0,973 |

İlk üç model arasındaki fark çok küçüktür. Veri seti küçük olduğu için bu puanlar gerçek hastalarda aynı başarıyı garanti etmez.

![Model karşılaştırma ekranı](images/model-karsilastirma.png)

## Yöntem

- **Ön işleme:** Eksik sayılar ortalamayla, eksik kategoriler en sık değerle doldurulur. Kategoriler one-hot ile kodlanır, sayılar ölçeklenir.
- **Veri sızıntısını önleme:** Ön işleme adımları Pipeline içindedir ve her katta yalnız eğitim verisinden öğrenilir.
- **Değerlendirme:** Sınıf oranını koruyan katlar (StratifiedKFold) kullanılır.

## Kurulum

```bash
git clone https://github.com/silaozbey34/kronik-bobrek-hastaligi-tahmini.git
cd kronik-bobrek-hastaligi-tahmini
pip install -r requirements.txt
streamlit run app.py
```

Uygulamada girilen hasta kayıtları yalnız bilgisayarınızdaki `patients.csv` dosyasına yazılır ve GitHub'a yüklenmez.

## Kullanılan teknolojiler

Python, Scikit-learn, Pandas, NumPy, Matplotlib, Streamlit

## Veri seti

Kaggle üzerinden alınan Chronic Kidney Disease veri seti (`ckd.csv`). Kayıtlar anonimdir.

## Geliştiren

Sıla Özbey
