
# 🏠 Ev Fiyatı Tahminleme Projesi (House Price Prediction)

Bu proje, King County (ABD) bölgesindeki ev satış verilerini kullanarak, bir evin fiziksel özelliklerine ve konumuna dayalı olarak satış fiyatını tahmin eden makine öğrenmesi modelleri geliştirir.

## 🎯 Proje Amacı

Bir evin metrekaresi, oda sayısı, yaşı ve konumu gibi faktörlerin fiyat üzerindeki etkisini analiz etmek ve **Lineer Regresyon** ile **Ridge Regresyon** algoritmalarını kullanarak fiyat tahmini yapmak.

## 📊 Veri Seti (`data.csv`)

Veri seti, Mayıs 2014 - Mayıs 2015 tarihleri arasında satılan evleri kapsamaktadır.

* **Hedef Değişken (Target):** `price` (Satış Fiyatı)
* **Önemli Özellikler (Features):**
  * `bedrooms`, `bathrooms`: Oda ve banyo sayıları.
  * `sqft_living`, `sqft_lot`: Yaşam alanı ve arsa metrekaresi.
  * `floors`: Kat sayısı.
  * `waterfront`: Deniz manzarası (0 veya 1).
  * `condition`, `view`: Evin durumu ve manzarası.
  * `city`: Evin bulunduğu şehir.
  * `yr_built`, `yr_renovated`: İnşa ve yenilenme yılları.

## ⚙️ Uygulanan Yöntemler ve İş Akışı

Proje, ham veriden tahmine kadar şu adımları izler:

### 1. Veri Temizleme

* Fiyatı `0` olarak girilmiş hatalı veriler temizlendi.
* Kritik özellikleri eksik olan satırlar veri setinden çıkarıldı.

### 2. Özellik Mühendisliği (Feature Engineering)

Modelin başarısını artırmak için mevcut verilerden yeni özellikler türetildi:

* **`effective_year` (Etkin Yıl):** Ev yenilenmişse yenilenme yılı, yenilenmemişse inşa yılı baz alındı.
* **`age` (Bina Yaşı):** Veri setinin toplandığı tarih (2015) baz alınarak binanın yaşı hesaplandı (`2015 - effective_year`). Bu sayede model, eski ama yenilenmiş bir ev ile eski ve bakımsız bir evi ayırt edebilir hale geldi.

### 3. Veri Ön İşleme (Preprocessing)

Veriler modele girmeden önce ölçeklendirildi:

* **Sayısal Veriler:** `StandardScaler` kullanılarak standartlaştırıldı.
* **Kategorik Veriler:** `city` (şehir) ve `waterfront` verileri `OneHotEncoder` ile sayısal vektörlere dönüştürüldü.

### 4. Modelleme

`Scikit-learn` kütüphanesinin **Pipeline** özelliği kullanılarak iki model kuruldu:

* **Linear Regression:** Temel regresyon modeli.
* **Ridge Regression:** Aşırı öğrenmeyi (overfitting) engellemek için L2 ceza terimi uygulayan model.

## 📈 Sonuçlar

Modellerin performansı, test seti üzerinde **MAE** (Ortalama Mutlak Hata) ve **RMSE** (Kök Ortalama Kare Hata) metrikleri ile değerlendirilmiştir.

| **Model**            | **MAE (Ortalama Hata)**             | **RMSE (Hata Kareler Ort.)** |
| -------------------------- | ----------------------------------------- | ---------------------------------- |
| **Lineer Regresyon** | ~$102,123                     | ~$158,345 |                                    |
| **Ridge Regresyon**  | ~$102,110                     | ~$158,310 |                                    |

Değerlendirme:

Bölgedeki ortalama ev fiyatının ~$540,000 olduğu göz önüne alındığında, modeller ortalama ~$102,000 sapma ile tahmin yapmaktadır. Ridge regresyon ve Lineer regresyon benzer sonuçlar vermiştir, bu da veri setinde ciddi bir aşırı öğrenme veya çoklu bağlantı sorunu olmadığını göstermektedir.
