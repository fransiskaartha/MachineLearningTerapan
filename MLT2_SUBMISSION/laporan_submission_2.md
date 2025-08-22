# Laporan Proyek Machine Learning - Fransiska Artha Apriani Samura
- Link dataset : https://www.kaggle.com/datasets/CooperUnion/anime-recommendations-database

## Project Overview

Industri anime telah mengalami pertumbuhan yang signifikan dalam beberapa tahun terakhir, dengan peningkatan jumlah judul dan basis penggemar global yang berkembang pesat. Berdasarkan laporan dari Grand View Research, pasar anime global bernilai sekitar $24.23 miliar pada tahun 2021 dan diperkirakan akan tumbuh dengan CAGR 9.7% dari 2022 hingga 2030 [1]. Dengan ribuan judul anime yang tersedia dan ratusan judul baru yang dirilis setiap tahun, pengguna seringkali kesulitan menemukan konten yang sesuai dengan preferensi mereka. 

Platform streaming seperti Crunchyroll, Funimation, dan Netflix telah menjadikan anime lebih mudah diakses, tetapi juga menciptakan tantangan "paradoks pilihan" di mana pengguna merasa kewalahan dengan terlalu banyak opsi. Hal ini dapat menyebabkan pengalaman pengguna yang kurang optimal dan menurunkan tingkat retensi platform. Sebuah studi oleh Nielsen menunjukkan bahwa 21% pengguna layanan streaming akan meninggalkan platform jika mereka kesulitan menemukan konten yang ingin ditonton [2].

Sistem rekomendasi telah terbukti efektif untuk mengatasi masalah ini dengan menyarankan konten yang relevan kepada pengguna berdasarkan preferensi mereka, sehingga meningkatkan engagement dan kepuasan pengguna. Menurut Netflix, sistem rekomendasi mereka menghemat sekitar $1 miliar per tahun dengan mengurangi churn rate pelanggan [3]. Untuk platform anime, sistem rekomendasi yang efektif menjadi semakin penting karena keragaman genre, gaya, dan tema yang luas dalam industri anime.

Proyek ini bertujuan untuk mengembangkan sistem rekomendasi anime yang dapat membantu pengguna menemukan anime yang sesuai dengan preferensi mereka, meningkatkan pengalaman penonton, dan potensial meningkatkan keterlibatan pengguna pada platform anime.

Dengan membangun sistem rekomendasi ini, diharapkan pengguna bisa mendapatkan saran produk yang lebih relevan, dan perusahaan dapat meningkatkan efisiensi penjualan melalui pendekatan yang lebih personal.

## Business Understanding

### Problem Statements

Untuk membangun sistem rekomendasi yang efektif, perlu dilakukan proses klarifikasi terhadap masalah yang ingin diselesaikan. Klarifikasi ini bertujuan agar solusi yang dibangun benar-benar menjawab kebutuhan pengguna dan bisnis.

1. Pengguna sering kali kesulitan menemukan produk yang sesuai dengan preferensinya di antara ribuan pilihan yang tersedia.

2. Perusahaan ingin meningkatkan pengalaman pengguna dan penjualan melalui sistem rekomendasi yang relevan dan personal.

### Goals

Tujuan dari proyek ini adalah:

1. Mengembangkan sistem rekomendasi berbasis konten (content-based filtering) yang dapat merekomendasikan anime berdasarkan kesamaan fitur (genre, tipe, rating) dengan anime yang disukai pengguna.
2. Mengembangkan sistem rekomendasi berbasis kolaboratif (collaborative filtering) yang dapat memprediksi rating yang akan diberikan pengguna terhadap anime berdasarkan pola rating pengguna lain.
3. Mengevaluasi dan membandingkan performa semua pendekatan dengan metrik evaluasi yang sesuai untuk memilih model terbaik, serta mengembangkan pendekatan hybrid yang menggabungkan kekuatan kedua sistem.

### Solution statements
Untuk mencapai tujuan yang telah ditetapkan, proyek ini menggunakan dua pendekatan utama dalam sistem rekomendasi, yaitu Content-Based Filtering dan Collaborative Filtering. Selain itu, dirancang pula kemungkinan pengembangan pendekatan Hybrid sebagai kombinasi dari keduanya.

**1. Content-Based Filtering**
- Pendekatan ini merekomendasikan anime berdasarkan **kemiripan fitur-fitur kontennya**, seperti:
    - Genre (action, romance, adventure, dll.),
    - Tipe (TV, movie, OVA, dll.),
    - Rating rata-rata.

- Model ini akan mencari anime yang mirip dengan anime yang telah diberi rating tinggi oleh pengguna, dengan mengukur kemiripan antar anime menggunakan teknik seperti TF-IDF, CountVectorizer, atau cosine similarity.

- Pendekatan ini cocok untuk pengguna baru (cold-start problem) yang belum banyak memberikan rating, namun memiliki daftar anime favorit yang bisa dijadikan acuan.

**2. Collaborative Filtering**
- Pendekatan ini merekomendasikan anime berdasarkan pola rating pengguna lain yang memiliki preferensi serupa. Implementasi dilakukan dengan User-Based Collaborative Filtering, yang bekerja dengan cara:

- Membangun matriks user-item berdasarkan rating,

- Menghitung kemiripan antar pengguna menggunakan cosine similarity,

- Memprediksi rating anime yang belum ditonton oleh pengguna berdasarkan rating dari pengguna-pengguna yang mirip.

- Metode ini efektif untuk menangkap tren umum dan eksplorasi anime baru yang belum pernah ditonton, namun membutuhkan data interaksi yang cukup untuk menghasilkan hasil yang akurat.

**3. Hybrid Recommendation (Opsional)**
- Untuk meningkatkan kualitas rekomendasi, pendekatan hybrid dapat diterapkan dengan menggabungkan skor dari content-based dan collaborative filtering. Misalnya, hasil rekomendasi dapat dihitung sebagai rata-rata tertimbang dari skor kedua model. Pendekatan ini bertujuan memanfaatkan kelebihan kedua sistem:

- Content-based lebih kuat dalam rekomendasi personal dan cold-start,

- Collaborative lebih baik dalam menemukan anime populer yang relevan secara kolektif.

- Pengembangan hybrid ini akan dipertimbangkan setelah evaluasi performa individual dari masing-masing model dasar dilakukan.

## Data Understanding
Proyek ini menggunakan dataset "Anime Recommendations Database" dari Kaggle yang dapat diakses melalui tautan berikut: [Anime Recommendations Database](https://www.kaggle.com/datasets/CooperUnion/anime-recommendations-database). Dataset ini berisi informasi tentang preferensi pengguna dari website MyAnimeList.net, terdiri dari 2 file utama:

1. **anime.csv** (12,294 baris, 7 kolom)
   - Data tentang anime (ID, judul, genre, tipe, jumlah episode, rating, jumlah anggota)
2. **rating.csv** (7,813,737 baris, 3 kolom)
   - Data rating yang diberikan pengguna untuk anime tertentu

### Variabel-variabel pada dataset:

#### anime.csv:
- **anime_id**: ID unik untuk setiap anime (int64)
- **name**: Judul anime (object)
- **genre**: Daftar genre anime yang dipisahkan koma (object)
- **type**: Tipe anime (TV, Movie, OVA, dll.) (object)
- **episodes**: Jumlah episode (object)
- **rating**: Rating rata-rata anime (float64)
- **members**: Jumlah anggota komunitas yang bergabung dengan "anime club" (int64)

#### rating.csv:
- **user_id**: ID unik untuk setiap pengguna (int64)
- **anime_id**: ID anime yang sesuai dengan anime.csv (int64)
- **rating**: Rating yang diberikan oleh pengguna (skala 1-10), -1 berarti pengguna telah menonton tetapi tidak memberikan rating (int64)

### Analisis Eksplorasi Data (EDA)

#### Statistik Deskriptif

Pada dataset anime, ditemukan beberapa statistik penting:
- Mean rating anime adalah 6.47 (dari skala 10)
- Median rating adalah 6.57
- Rating minimum adalah 1.67 dan maksimum adalah 10.0
- Rata-rata jumlah episode adalah 12.38, dengan median 2 episode
- Jumlah episode bervariasi dari 1 hingga 1818

Pada dataset rating, statistik penting yang terlihat:
- Rata-rata rating yang diberikan pengguna adalah 6.14 (dari skala 10)
- 25% rating berada pada 6 atau di bawahnya, 50% pada 7 atau di bawahnya, dan 75% pada 9 atau di bawahnya

#### Missing Values

=> Terdapat beberapa missing values dalam dataset anime:
- 62 missing values pada kolom genre
- 25 missing values pada kolom type
- 230 missing values pada kolom rating
- Tidak ada missing values pada kolom lainnya

=> Dataset rating tidak memiliki missing values.

#### Distribusi Tipe Anime
![Distribusi Tipe Anime](output1.png)

Berdasarkan visualisasi, distribusi tipe anime adalah sebagai berikut:
- TV series (sekitar 3700+ judul anime)
- OVA (Original Video Animation) (sekitar 3200+ judul anime)
- Movie (Film) (sekitar 2300+ judul anime)
- Anime Jenis Special (sekitar 1700+ judul anime)
- ONA (Original Net Animation) (sekitar 600+ judul anime)
- Anime Genre Music (sekitar 400+ judul anime)

Distribusi ini mencerminkan fokus industri anime pada produksi serial TV, diikuti oleh OVA dan film.

#### Distribusi Rating Anime
![Distribusi Rating Anime](output2.png)

Berdasarkan distribusi rating anime yang diamati:
- Sebagian besar anime mendapat penilaian dalam rentang 6 hingga 8 poin. 
- Titik tertinggi dari distribusi terkonsentrasi pada rating sekitar 7. 
- Hanya sebagian kecil anime yang memperoleh rating sangat rendah (di bawah 4) maupun sangat tinggi (di atas 9). 
- Grafik KDE memperlihatkan pola distribusi yang cukup halus dengan beberapa puncak kecil yang menunjukkan karakteristik multi-modal.

#### Distribusi Jumlah Episode

![Distribusi Jumlah Episode](output3.png)

Histogram memperlihatkan distribusi jumlah episode yang sangat condong ke arah kiri:

- Sebagian besar anime terdiri dari 1-2 episode saja, yang umumnya berupa film, episode khusus, atau OVA
- Terlihat adanya konsentrasi yang mencolok pada 12-13 episode, mengikuti standar format anime satu musim
- Puncak distribusi lainnya muncul pada rentang 24-26 episode, sesuai dengan pola anime dua musim
- Setelah episode ke-26, frekuensi mengalami penurunan tajam, namun masih terlihat sedikit kenaikan di kisaran 50-52 episode

#### Anime Populer dengan Rating Tertinggi

![Top 10 Anime dengan Rating Tertinggi](output4.png)
- Kimi no Na wa. (Your Name) - Rating 9.37
- Steins;Gate - Rating 9.17
- Fullmetal Alchemist: Brotherhood - Rating 9.26
- Gintama° - Rating 9.25
- Hunter x Hunter (2011) - Rating 9.16

#### Distribusi Genre Anime

![Top 20 Genre Anime](output5.png)

Genre Comedy sangat dominan (sekitar 4500+ judul anime), kemudian Action berada di peringkat 2 (sekitar 2500+ judul anime), lalu Adventure dan Fantasy menempati posisi ke 3 dan ke empat. Ini menunjukkan preferensi kuat dalam industri anime untuk konten humor, cerita petualangan, dan pertempuran.

#### Distribusi Rating oleh Pengguna

![Distribusi Rating oleh Pengguna](output6.png)

Histogram ini menggambarkan sebaran rating yang diberikan oleh pengguna:
- Rating 8 adalah yang paling umum diberikan (sekitar 1.6+ juta kali)
- Rating 7 adalah yang kedua paling umum (sekitar 1.4+ juta kali)
- Rating 9 dan 10 juga cukup sering muncul
- Rating 1-4 sangat jarang diberikan

Distribusi yang sangat condong ke arah rating tinggi ini menunjukkan kecenderungan pengguna untuk memberikan rating positif untuk anime yang mereka tonton.

#### Aktivitas Pengguna

![Aktivitas Pengguna](output7.png)

Hasil analisis perilaku pengguna menunjukkan:
1. Pola Pemberian Rating per Pengguna:
- Kebanyakan pengguna cenderung memberikan rating dalam jumlah  terbatas (di bawah 200)
- Distribusi condong ke kiri, mengindikasikan dominasi pengguna yang tidak terlalu aktif

2. Pola Rating Rata-rata per Pengguna:
- Sebagian besar pengguna memberikan rating rata-rata dalam kisaran 7 hingga 9
- Distribusi cenderung ke kanan, memperlihatkan tendensi pemberian nilai tinggi
- Terdapat banyak pengguna dengan rating rata-rata sempurna (10), mencerminkan sikap yang sangat apresiatif

#### Korelasi antara Popularitas dan Rating

![Korelasi Antara Popularitas dan Rating](output8.png)

Nilai korelasi Pearson sebesar 0.3392 antara jumlah pengguna dan rating rata-rata mengindikasikan adanya hubungan positif yang tidak terlalu kuat. Hal ini menunjukkan bahwa anime dengan popularitas tinggi umumnya memperoleh penilaian yang relatif lebih baik, namun hubungan tersebut tidak begitu signifikan.

## Data Preparation
Berikut tahapan data prepatation yang dilakukan:

### 1. Penanganan Missing Values
**Tujuan:**
Membersihkan nilai kosong dari `anime_df` dan `rating_df` agar data siap dianalisis atau digunakan dalam model machine learning.

**Tahapan & Metode:**
1. **Duplikasi Dataframe**
```python
anime_clean = anime_df.copy()
rating_clean = rating_df.copy()
```
Dilakukan untuk menjaga data asli tetap aman.

2. **Konversi Kolom Episodes ke Numerik**
```python
anime_clean['episodes'] = pd.to_numeric(anime_clean['episodes'], errors='coerce')
```
Nilai non-numerik jadi `NaN`.

3. **Penanganan Nilai Kosong:**
```python
anime_clean['genre'] = anime_clean['genre'].fillna('Unknown')
anime_clean['type'] = anime_clean['type'].fillna('Unknown')
anime_clean['episodes'] = anime_clean['episodes'].fillna(anime_clean['episodes'].median())
anime_clean['rating'] = anime_clean['rating'].fillna(anime_clean['rating'].median())
```
* `'Unknown'` untuk kolom kategori
* **Median** untuk nilai numerik

4. **Hapus Rating Tidak Valid**
```python
rating_clean = rating_clean[rating_clean['rating'] > 0]
```
* Rating `-1` dibuang karena tidak bermakna.

**Kenapa Penangan Missing Values Penting?**

* Untuk menghindari error saat training model
* Data jadi konsisten dan bersih
* Median mengurangi pengaruh outlier

**Output:**

* `anime_clean` dan `rating_clean` bebas missing value dan siap digunakan.

### 2. Ekstraksi dan Pembuatan Fitur
```python
def feature_engineering(anime_clean):
    """Mengembangkan atribut tambahan untuk sistem rekomendasi"""
    
    # 1. Pengelompokan berdasarkan durasi episode
    def categorize_episodes(episodes):
        if episodes == 1:
            return 'Movie/Special'
        elif episodes <= 6:
            return 'Very Short'
        elif episodes <= 12:
            return 'Short'
        elif episodes <= 24:
            return 'Medium'
        else:
            return 'Long'
    
    anime_features['episodes_category'] = anime_features['episodes'].apply(categorize_episodes)
    
    # 2. Klasifikasi tingkat rating
    def categorize_rating(rating):
        if rating < 5:
            return 'Poor'
        elif rating < 7:
            return 'Average'
        elif rating < 8:
            return 'Good'
        else:
            return 'Excellent'
    
    anime_features['rating_category'] = anime_features['rating'].apply(categorize_rating)
    
    # 3. Kombinasi fitur untuk content-based filtering (menggabungkan genre, type, score_level, dan episode_group)
    anime_features['soup'] = anime_features['genre'] + ' ' + anime_features['type'] + ' ' + \
                            anime_features['rating_category'] + ' ' + anime_features['episodes_category']
```

Ekstraksi dan Pembuatan Fitur dilakukan untuk membuat fitur baru yang lebih informatif:
1. **episodes_category**: Mengkategorikan anime berdasarkan jumlah episode (Movie/Special, Very Short, Short, Medium, Long)
2. **rating_category**: Mengkategorikan anime berdasarkan rating (Poor, Average, Good, Excellent)
3. **soup**: Gabungan genre, type, rating_category, dan episodes_category untuk content-based filtering

Fitur-fitur baru ini berkontribusi dalam meningkatkan kinerja sistem rekomendasi dengan memberikan representasi data yang lebih mendalam dan terorganisir. Sebagai contoh, kategori episode memungkinkan sistem untuk membedakan format anime (film vs serial TV), sedangkan kategori rating membantu dalam menilai kualitas anime.

### 3. Melihat Hasil Feature Engineering
Tujuan: Menampilkan hasil akhir dari proses feature engineering yang telah dilakukan pada dataset anime_features.
```python
print("Contoh hasil feature engineering:")
anime_features[['name', 'genre', 'type', 'episodes', 'rating',
               'episodes_category', 'rating_category', 'soup']].head()
```
Kode ini menampilkan 5 baris pertama dari dataframe anime_features dengan kolom:
- name, genre, type, episodes, rating: fitur asli
- episodes_category: hasil kategorisasi jumlah episode
- rating_category: hasil kategorisasi skor rating
- soup: gabungan fitur teks untuk analisis konten (biasanya untuk TF-IDF atau rekomendasi)

Atribut-atribut baru ini akan membantu algoritma dalam memahami karakteristik anime secara lebih mendalam.

### 4. Persiapan Dataset untuk Content-Based Filtering
Tujuan: Menyiapkan dataset yang hanya berisi fitur relevan untuk sistem rekomendasi berbasis konten (content-based filtering).
```python
content_df = anime_features[['anime_id', 'name', 'genre', 'type', 'episodes', 'rating', 'soup']].copy()

content_df['anime_id'] = content_df['anime_id'].astype(str)
```
**Penjelasan Proses:**
1. Seleksi Kolom Penting:
=> Hanya kolom yang relevan untuk analisis konten yang disimpan: anime_id, name, genre, type, episodes, rating, dan soup.

2. Konversi Tipe ID:
=> anime_id diubah ke string agar bisa digunakan sebagai identifier unik saat pencocokan konten.

**Output:**
- content_df: dataframe siap pakai untuk membuat sistem rekomendasi berbasis konten.
- Log total data:
```python
print(f"Total record: {len(content_df)}")
```
Hasil output memperlihatkan bahwa dataset untuk content-based filtering telah berhasil dipersiapkan, dengan total 12,294 record data dan dataset sudah siap untuk diimplementasikan dalam pemodelan content-based filtering.

### 5. Representasi Teks dengan TF-IDF untuk Content-Based Filtering
Untuk menyiapkan data yang akan digunakan dalam content-based filtering, saya melakukan transformasi terhadap kolom soup menggunakan TF-IDF Vectorizer.

TF-IDF (Term Frequency-Inverse Document Frequency) adalah teknik representasi teks yang mengukur pentingnya suatu kata dalam sebuah dokumen relatif terhadap seluruh korpus. Proses ini menghasilkan representasi numerik dari data teks, yang memungkinkan sistem menghitung kemiripan antar anime berdasarkan kontennya.
```python
# Setup TF-IDF Vectorizer
tfidf = TfidfVectorizer(stop_words='english')

# Transformasi kolom 'soup'
tfidf_matrix = tfidf.fit_transform(content_df['soup'])

print(f"Dimensi matriks TF-IDF: {tfidf_matrix.shape}")
```
Matriks tfidf_matrix yang dihasilkan akan digunakan pada tahap modeling untuk menghitung cosine similarity antar anime. Dengan langkah ini, sistem rekomendasi dapat memahami kesamaan konten antar judul anime.
Dengan matriks TF-IDF ini, data teks telah siap digunakan oleh model content-based filtering untuk menghitung kemiripan antar anime berdasarkan fitur kontennya.

### 6. Persiapan Dataset untuk Collaborative Filtering
Tujuan: Menyiapkan data interaksi user–anime untuk digunakan dalam sistem collaborative filtering.

**Proses & Alasan:**
1. Copy rating_clean:
➤ Hindari perubahan langsung pada data asli.
2. Filter anime_id valid:
```python
collab_df['anime_id'] = collab_df['anime_id'].astype(str)
```
3. Ubah user_id & anime_id ke string:
➤ Format string lebih fleksibel untuk pemetaan dan indexing.
4. Sampling (jika >100.000):
➤ Untuk efisiensi memori dan kecepatan training.
```python
collab_df = collab_df.sample(n=100000, random_state=42)
```
**Hasil Output:**
- Total record: 100.000
- User unik: 35.568
- Anime unik: 5.566

**Siap Digunakan Untuk:**
- Model rekomendasi berbasis kolaborasi, misalnya:
- Matrix Factorization (SVD)
- User-Item KNN

Dengan tahap ini, dataset collab_df telah siap digunakan untuk membangun model rekomendasi berbasis kolaborasi seperti SVD atau KNN.

### 7. Pembagian Dataset untuk Evaluasi
Tujuan: Memisahkan dataset collab_df menjadi data training dan data testing untuk evaluasi model collaborative filtering.

**Proses:**
```python
    train_df, test_df = train_test_split(
        collab_df,
        test_size=0.2,
        random_state=42
    )
```
- 80% data → train_df (melatih model)
- 20% data → test_df (mengukur akurasi/presisi)
- random_state=42 untuk hasil yang konsisten.

**Hasil:**
- Dataset training: 80.000 record
- Dataset testing: 20.000 record

**Kenapa Ini Penting?**
- Mencegah overfitting
- Mengukur performa model secara obyektif pada data baru

Pemisahan ini penting untuk menilai sejauh mana model dapat melakukan generalisasi terhadap data baru yang belum pernah dilihat sebelumnya.

## Modeling
Dalam tahap modeling, dikembangkan tiga pendekatan sistem rekomendasi: Content-Based Filtering, Collaborative Filtering, dan Hybrid Filtering. Tujuan utama dari sistem ini adalah menyajikan top-N rekomendasi anime yang relevan bagi pengguna.


### 1. Content-Based Filtering
=> Model ini merekomendasikan anime berdasarkan kemiripan konten antar anime. Fitur-fitur seperti genre, studio, synopsis, dan lain-lain digabung dalam satu kolom (soup), lalu diubah menjadi representasi numerik menggunakan TF-IDF (Term Frequency-Inverse Document Frequency). Kemudian dihitung cosine similarity antar semua anime.

Dalam tahap pemodelan ini, saya menggunakan hasil vektorisasi TF-IDF yang telah disiapkan pada tahap Data Preparation untuk membangun model Content-Based Filtering. Fitur-fitur yang telah diubah menjadi representasi numerik dengan menggunakan TF-IDF kemudian digunakan untuk menghitung cosine similarity antar anime.

Model content-based filtering ini merekomendasikan anime berdasarkan kesamaan kontennya dengan anime yang sudah disukai oleh pengguna. Dengan mengukur kemiripan antar anime menggunakan cosine similarity, model ini dapat memberikan rekomendasi anime yang memiliki genre, tipe, atau karakteristik lain yang serupa.

=> Contoh Output:
Berikut adalah contoh top-10 rekomendasi untuk anime "Taka no Tsume 8: Yoshida-kun no X-Files" (Comedy, Parody):

<div>
<style scoped>
    .dataframe tbody tr th:only-of-type {
        vertical-align: middle;
    }

    .dataframe tbody tr th {
        vertical-align: top;
    }

    .dataframe thead th {
        text-align: right;
    }
</style>
<table border="1" class="dataframe">
  <thead>
    <tr style="text-align: right;">
      <th></th>
      <th>anime_id</th>
      <th>name</th>
      <th>genre</th>
      <th>similarity_score</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <th>5335</th>
      <td>2550</td>
      <td>Onboro Film</td>
      <td>Comedy, Parody</td>
      <td>0.818375</td>
    </tr>
    <tr>
      <th>5767</th>
      <td>2840</td>
      <td>Youkoso Lodoss-tou e!</td>
      <td>Comedy, Parody</td>
      <td>0.818375</td>
    </tr>
    <tr>
      <th>6233</th>
      <td>19165</td>
      <td>Fate/Zero Cafe</td>
      <td>Comedy, Parody</td>
      <td>0.818375</td>
    </tr>
    <tr>
      <th>6578</th>
      <td>18109</td>
      <td>Glass no Kamen Desu ga the Movie: Onna Spy no ...</td>
      <td>Comedy, Parody</td>
      <td>0.818375</td>
    </tr>
    <tr>
      <th>10416</th>
      <td>3575</td>
      <td>Sugai-kun to Kazoku Ishi The Movie</td>
      <td>Comedy, Parody</td>
      <td>0.818375</td>
    </tr>
    <tr>
      <th>10510</th>
      <td>25987</td>
      <td>Tensai Bakavon: Yomigaeru Flanders no Inu</td>
      <td>Comedy, Parody</td>
      <td>0.818375</td>
    </tr>
    <tr>
      <th>8301</th>
      <td>23185</td>
      <td>Chamebou Kuukijuu no Maki</td>
      <td>Comedy</td>
      <td>0.802008</td>
    </tr>
    <tr>
      <th>7054</th>
      <td>3473</td>
      <td>Souseiki</td>
      <td>Parody</td>
      <td>0.773522</td>
    </tr>
    <tr>
      <th>41</th>
      <td>32366</td>
      <td>Gintama°: Aizome Kaori-hen</td>
      <td>Comedy, Parody</td>
      <td>0.756251</td>
    </tr>
    <tr>
      <th>6999</th>
      <td>10520</td>
      <td>Nurse Witch Komugi-chan Magikarte Z Special</td>
      <td>Comedy, Parody</td>
      <td>0.754357</td>
    </tr>
  </tbody>
</table>
</div>

Rekomendasi ini sangat konsisten dengan genre anime asli (Comedy, Parody), menunjukkan bahwa model content-based berhasil mengidentifikasi anime dengan konten serupa.

=> Kelebihan:
- Tidak memerlukan data pengguna.
- Cocok untuk menangani cold-start user (user baru).

=> Kekurangan:
- Rekomendasi hanya berdasarkan informasi konten, sehingga bisa menjadi repetitif.
- Kurang menangkap preferensi pribadi pengguna.

### 2. Collaborative Filtering
Model ini memanfaatkan interaksi pengguna dengan anime (misalnya rating) untuk membuat prediksi rating terhadap anime yang belum ditonton. Terdapat dua algoritma yang digunakan:

a. SVD (Singular Value Decomposition)
Kode Utama:
```python
svd_model = SVD(n_factors=100, n_epochs=20, lr_all=0.005, reg_all=0.02)
train_data = Dataset.load_from_df(train_df[['user_id', 'anime_id', 'rating']], reader)
svd_model.fit(train_data.build_full_trainset())
```
**Contoh Output:**
<div>
<style scoped>
    .dataframe tbody tr th:only-of-type {
        vertical-align: middle;
    }

    .dataframe tbody tr th {
        vertical-align: top;
    }

    .dataframe thead th {
        text-align: right;
    }
</style>
<table border="1" class="dataframe">
  <thead>
    <tr style="text-align: right;">
      <th></th>
      <th>anime_id</th>
      <th>predicted_rating</th>
      <th>name</th>
      <th>genre</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <th>0</th>
      <td>265</td>
      <td>7.400986</td>
      <td>Hajime no Ippo: Mashiba vs. Kimura</td>
      <td>Comedy, Shounen, Sports</td>
    </tr>
    <tr>
      <th>1</th>
      <td>138</td>
      <td>7.388801</td>
      <td>Hunter x Hunter: Greed Island</td>
      <td>Action, Adventure, Shounen, Super Power</td>
    </tr>
    <tr>
      <th>2</th>
      <td>44</td>
      <td>7.360450</td>
      <td>Rurouni Kenshin: Meiji Kenkaku Romantan - Tsui...</td>
      <td>Action, Drama, Historical, Martial Arts, Roman...</td>
    </tr>
    <tr>
      <th>3</th>
      <td>12531</td>
      <td>7.319329</td>
      <td>Sakamichi no Apollon</td>
      <td>Drama, Josei, Music, Romance, School</td>
    </tr>
    <tr>
      <th>4</th>
      <td>10379</td>
      <td>7.273238</td>
      <td>Natsume Yuujinchou San</td>
      <td>Drama, Fantasy, Shoujo, Slice of Life, Superna...</td>
    </tr>
    <tr>
      <th>5</th>
      <td>877</td>
      <td>7.245933</td>
      <td>Nana</td>
      <td>Comedy, Drama, Music, Romance, Shoujo, Slice o...</td>
    </tr>
    <tr>
      <th>6</th>
      <td>32998</td>
      <td>7.240193</td>
      <td>91 Days</td>
      <td>Action, Drama, Historical</td>
    </tr>
    <tr>
      <th>7</th>
      <td>223</td>
      <td>7.233870</td>
      <td>Dragon Ball</td>
      <td>Adventure, Comedy, Fantasy, Martial Arts, Shou...</td>
    </tr>
    <tr>
      <th>8</th>
      <td>226</td>
      <td>7.230884</td>
      <td>Elfen Lied</td>
      <td>Action, Drama, Horror, Psychological, Romance,...</td>
    </tr>
    <tr>
      <th>9</th>
      <td>10165</td>
      <td>7.215496</td>
      <td>Nichijou</td>
      <td>Comedy, School, Slice of Life</td>
    </tr>
  </tbody>
</table>
</div>

=> Kelebihan:
- Menangkap hubungan tersembunyi antar pengguna dan item.
- Akurat dan scalable.

=> Kekurangan:
- Tidak bisa bekerja dengan baik jika data interaksi minim (cold-start problem).

b. KNN (K-Nearest Neighbors)
Kode Utama:
```python
knn_model = KNNBasic(k=50, sim_options={'name': 'pearson_baseline', 'user_based': False})
train_data = Dataset.load_from_df(train_df[['user_id', 'anime_id', 'rating']], reader)
knn_model.fit(train_data.build_full_trainset())
```
**Contoh Output:**
<div>
<style scoped>
    .dataframe tbody tr th:only-of-type {
        vertical-align: middle;
    }

    .dataframe tbody tr th {
        vertical-align: top;
    }

    .dataframe thead th {
        text-align: right;
    }
</style>
<table border="1" class="dataframe">
  <thead>
    <tr style="text-align: right;">
      <th></th>
      <th>anime_id</th>
      <th>predicted_rating</th>
      <th>name</th>
      <th>genre</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <th>0</th>
      <td>8074</td>
      <td>10.000000</td>
      <td>Highschool of the Dead</td>
      <td>Action, Ecchi, Horror, Supernatural</td>
    </tr>
    <tr>
      <th>1</th>
      <td>31000</td>
      <td>7.810288</td>
      <td>Kizuna: Ningen no Uta Part 2</td>
      <td>Drama, Kids</td>
    </tr>
    <tr>
      <th>2</th>
      <td>30336</td>
      <td>7.810288</td>
      <td>Tori</td>
      <td>Dementia</td>
    </tr>
    <tr>
      <th>3</th>
      <td>907</td>
      <td>7.810288</td>
      <td>Princess Princess</td>
      <td>Comedy, School, Shoujo</td>
    </tr>
    <tr>
      <th>4</th>
      <td>28551</td>
      <td>7.810288</td>
      <td>Boku wa Sugu ni Nigetanda: Higashi Nihon Daish...</td>
      <td>Drama, Kids</td>
    </tr>
    <tr>
      <th>5</th>
      <td>1645</td>
      <td>7.810288</td>
      <td>Harlock Saga: Nibelung no Yubiwa</td>
      <td>Action, Adventure, Drama, Sci-Fi, Seinen, Space</td>
    </tr>
    <tr>
      <th>6</th>
      <td>2354</td>
      <td>7.810288</td>
      <td>Devilman: Tanjou-hen</td>
      <td>Demons, Horror, Sci-Fi, Supernatural</td>
    </tr>
    <tr>
      <th>7</th>
      <td>2677</td>
      <td>7.810288</td>
      <td>Doraemon Movie 11: Nobita to Animal Planet</td>
      <td>Adventure, Comedy, Fantasy, Kids, Sci-Fi, Shounen</td>
    </tr>
    <tr>
      <th>8</th>
      <td>2124</td>
      <td>7.810288</td>
      <td>Code Geass: Hangyaku no Lelouch Recaps</td>
      <td>Action, Mecha, Military, School, Super Power</td>
    </tr>
    <tr>
      <th>9</th>
      <td>1985</td>
      <td>7.810288</td>
      <td>UFO Robo Grendizer</td>
      <td>Mecha, Sci-Fi, Shounen</td>
    </tr>
  </tbody>
</table>
</div>

=> Kelebihan:
- Lebih mudah diinterpretasi (berbasis kemiripan item).
- Cocok untuk dataset kecil-menengah.
 
=> Kekurangan:
- Performa menurun saat jumlah user/item besar.

### 3. Hybrid Filtering
Model ini menggabungkan pendekatan content-based dan collaborative filtering menggunakan parameter alpha sebagai bobot pembobot. Strateginya adalah:
- Jika user aktif: gunakan collaborative filtering (SVD/KNN).
- Jika user baru atau terjadi error: fallback ke content-based atau top-rated anime.
- Jika alpha = 0.5, maka kontribusi keduanya setara. 
- Jika alpha mendekati 1, sistem lebih menekankan pada content-based.
```python
def get_hybrid_recommendations(user_id, content_weight=0.3, collab_weight=0.7, top_n=10):
    """
    Memberikan rekomendasi hybrid dengan menggabungkan content-based dan collaborative filtering
    
    Parameters:
    - user_id: ID pengguna
    - content_weight: Bobot untuk content-based (default: 0.3)
    - collab_weight: Bobot untuk collaborative filtering (default: 0.7)
    - top_n: Jumlah rekomendasi yang diinginkan
    """
```
...lanjut kode selanjutnya

Model hybrid menggunakan parameter alpha untuk menyesuaikan bobot dari masing-masing pendekatan:
- alpha = 0 hanya menggunakan collaborative filtering
- alpha = 1 hanya menggunakan content-based filtering
- alpha = 0.5 memberikan bobot yang sama untuk kedua pendekatan

#### Contoh Rekomendasi Hybrid (alpha = 0.5):

Berikut adalah contoh top-10 rekomendasi hybrid untuk user ID 42635 dan anime 'Santa Company' (ID: 16381):

<div>
<style scoped>
    .dataframe tbody tr th:only-of-type {
        vertical-align: middle;
    }

    .dataframe tbody tr th {
        vertical-align: top;
    }

    .dataframe thead th {
        text-align: right;
    }
</style>
<table border="1" class="dataframe">
  <thead>
    <tr style="text-align: right;">
      <th></th>
      <th>anime_id</th>
      <th>name</th>
      <th>genre</th>
      <th>type</th>
      <th>rating</th>
      <th>hybrid_score</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <th>234</th>
      <td>265</td>
      <td>Hajime no Ippo: Mashiba vs. Kimura</td>
      <td>Comedy, Shounen, Sports</td>
      <td>OVA</td>
      <td>8.28</td>
      <td>0.7000</td>
    </tr>
    <tr>
      <th>202</th>
      <td>138</td>
      <td>Hunter x Hunter: Greed Island</td>
      <td>Action, Adventure, Shounen, Super Power</td>
      <td>OVA</td>
      <td>8.33</td>
      <td>0.6748</td>
    </tr>
    <tr>
      <th>21</th>
      <td>44</td>
      <td>Rurouni Kenshin: Meiji Kenkaku Romantan - Tsui...</td>
      <td>Action, Drama, Historical, Martial Arts, Roman...</td>
      <td>OVA</td>
      <td>8.83</td>
      <td>0.6163</td>
    </tr>
    <tr>
      <th>114</th>
      <td>12531</td>
      <td>Sakamichi no Apollon</td>
      <td>Drama, Josei, Music, Romance, School</td>
      <td>TV</td>
      <td>8.48</td>
      <td>0.5314</td>
    </tr>
    <tr>
      <th>46</th>
      <td>10379</td>
      <td>Natsume Yuujinchou San</td>
      <td>Drama, Fantasy, Shoujo, Slice of Life, Superna...</td>
      <td>TV</td>
      <td>8.67</td>
      <td>0.4362</td>
    </tr>
    <tr>
      <th>83</th>
      <td>877</td>
      <td>Nana</td>
      <td>Comedy, Drama, Music, Romance, Shoujo, Slice o...</td>
      <td>TV</td>
      <td>8.55</td>
      <td>0.3798</td>
    </tr>
    <tr>
      <th>620</th>
      <td>32998</td>
      <td>91 Days</td>
      <td>Action, Drama, Historical</td>
      <td>TV</td>
      <td>7.93</td>
      <td>0.3679</td>
    </tr>
    <tr>
      <th>346</th>
      <td>223</td>
      <td>Dragon Ball</td>
      <td>Adventure, Comedy, Fantasy, Martial Arts, Shou...</td>
      <td>TV</td>
      <td>8.16</td>
      <td>0.3549</td>
    </tr>
    <tr>
      <th>760</th>
      <td>226</td>
      <td>Elfen Lied</td>
      <td>Action, Drama, Horror, Psychological, Romance,...</td>
      <td>TV</td>
      <td>7.85</td>
      <td>0.3487</td>
    </tr>
    <tr>
      <th>97</th>
      <td>10165</td>
      <td>Nichijou</td>
      <td>Comedy, School, Slice of Life</td>
      <td>TV</td>
      <td>8.52</td>
      <td>0.3169</td>
    </tr>
  </tbody>
</table>
</div>

Rekomendasi hybrid ini menunjukkan bahwa sistem berhasil mengkombinasikan anime bergenre Fantasy yang mirip dengan anime sebelumnya (melalui content-based filtering), serta anime populer dan relevan berdasarkan perilaku pengguna lain (melalui collaborative filtering), sehingga menghasilkan daftar rekomendasi yang seimbang dan bervariasi.

#### Demo Hybrid:

<div>
<style scoped>
    .dataframe tbody tr th:only-of-type {
        vertical-align: middle;
    }

    .dataframe tbody tr th {
        vertical-align: top;
    }

    .dataframe thead th {
        text-align: right;
    }
</style>
<table border="1" class="dataframe">
  <thead>
    <tr style="text-align: right;">
      <th></th>
      <th>anime_id</th>
      <th>name</th>
      <th>genre</th>
      <th>type</th>
      <th>rating</th>
      <th>hybrid_score</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <th>234</th>
      <td>265</td>
      <td>Hajime no Ippo: Mashiba vs. Kimura</td>
      <td>Comedy, Shounen, Sports</td>
      <td>OVA</td>
      <td>8.28</td>
      <td>0.7000</td>
    </tr>
    <tr>
      <th>202</th>
      <td>138</td>
      <td>Hunter x Hunter: Greed Island</td>
      <td>Action, Adventure, Shounen, Super Power</td>
      <td>OVA</td>
      <td>8.33</td>
      <td>0.6748</td>
    </tr>
    <tr>
      <th>21</th>
      <td>44</td>
      <td>Rurouni Kenshin: Meiji Kenkaku Romantan - Tsui...</td>
      <td>Action, Drama, Historical, Martial Arts, Roman...</td>
      <td>OVA</td>
      <td>8.83</td>
      <td>0.6163</td>
    </tr>
    <tr>
      <th>114</th>
      <td>12531</td>
      <td>Sakamichi no Apollon</td>
      <td>Drama, Josei, Music, Romance, School</td>
      <td>TV</td>
      <td>8.48</td>
      <td>0.5314</td>
    </tr>
    <tr>
      <th>46</th>
      <td>10379</td>
      <td>Natsume Yuujinchou San</td>
      <td>Drama, Fantasy, Shoujo, Slice of Life, Superna...</td>
      <td>TV</td>
      <td>8.67</td>
      <td>0.4362</td>
    </tr>
    <tr>
      <th>83</th>
      <td>877</td>
      <td>Nana</td>
      <td>Comedy, Drama, Music, Romance, Shoujo, Slice o...</td>
      <td>TV</td>
      <td>8.55</td>
      <td>0.3798</td>
    </tr>
    <tr>
      <th>620</th>
      <td>32998</td>
      <td>91 Days</td>
      <td>Action, Drama, Historical</td>
      <td>TV</td>
      <td>7.93</td>
      <td>0.3679</td>
    </tr>
    <tr>
      <th>346</th>
      <td>223</td>
      <td>Dragon Ball</td>
      <td>Adventure, Comedy, Fantasy, Martial Arts, Shou...</td>
      <td>TV</td>
      <td>8.16</td>
      <td>0.3549</td>
    </tr>
    <tr>
      <th>760</th>
      <td>226</td>
      <td>Elfen Lied</td>
      <td>Action, Drama, Horror, Psychological, Romance,...</td>
      <td>TV</td>
      <td>7.85</td>
      <td>0.3487</td>
    </tr>
    <tr>
      <th>97</th>
      <td>10165</td>
      <td>Nichijou</td>
      <td>Comedy, School, Slice of Life</td>
      <td>TV</td>
      <td>8.52</td>
      <td>0.3169</td>
    </tr>
  </tbody>
</table>
</div>

Comparison alpha 0.3 vs 0.7
1. **Alpha = 0.3** (Menekankan collaborative filtering):

<div>
<style scoped>
    .dataframe tbody tr th:only-of-type {
        vertical-align: middle;
    }

    .dataframe tbody tr th {
        vertical-align: top;
    }

    .dataframe thead th {
        text-align: right;
    }
</style>
<table border="1" class="dataframe">
  <thead>
    <tr style="text-align: right;">
      <th></th>
      <th>name</th>
      <th>genre</th>
      <th>hybrid_score</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <th>234</th>
      <td>Hajime no Ippo: Mashiba vs. Kimura</td>
      <td>Comedy, Shounen, Sports</td>
      <td>0.7000</td>
    </tr>
    <tr>
      <th>202</th>
      <td>Hunter x Hunter: Greed Island</td>
      <td>Action, Adventure, Shounen, Super Power</td>
      <td>0.6540</td>
    </tr>
    <tr>
      <th>21</th>
      <td>Rurouni Kenshin: Meiji Kenkaku Romantan - Tsui...</td>
      <td>Action, Drama, Historical, Martial Arts, Roman...</td>
      <td>0.5470</td>
    </tr>
    <tr>
      <th>114</th>
      <td>Sakamichi no Apollon</td>
      <td>Drama, Josei, Music, Romance, School</td>
      <td>0.3918</td>
    </tr>
    <tr>
      <th>2199</th>
      <td>Mouryou no Hako</td>
      <td>Mystery, Seinen, Supernatural, Thriller</td>
      <td>0.2337</td>
    </tr>
  </tbody>
</table>
</div>


2. **Alpha = 0.7** (Menekankan content-based filtering):

<div>
<style scoped>
    .dataframe tbody tr th:only-of-type {
        vertical-align: middle;
    }

    .dataframe tbody tr th {
        vertical-align: top;
    }

    .dataframe thead th {
        text-align: right;
    }
</style>
<table border="1" class="dataframe">
  <thead>
    <tr style="text-align: right;">
      <th></th>
      <th>name</th>
      <th>genre</th>
      <th>hybrid_score</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <th>2199</th>
      <td>Mouryou no Hako</td>
      <td>Mystery, Seinen, Supernatural, Thriller</td>
      <td>0.5453</td>
    </tr>
    <tr>
      <th>5143</th>
      <td>Kagewani</td>
      <td>Horror, Mystery, Supernatural, Thriller</td>
      <td>0.5111</td>
    </tr>
    <tr>
      <th>5144</th>
      <td>Kagewani: Shou</td>
      <td>Horror, Mystery, Supernatural, Thriller</td>
      <td>0.5111</td>
    </tr>
    <tr>
      <th>1805</th>
      <td>Trinity Blood</td>
      <td>Action, Supernatural, Vampire</td>
      <td>0.5029</td>
    </tr>
    <tr>
      <th>1483</th>
      <td>Vampire Knight Guilty</td>
      <td>Drama, Mystery, Romance, Shoujo, Supernatural,...</td>
      <td>0.5004</td>
    </tr>
  </tbody>
</table>
</div>

Perubahan nilai alpha jelas mempengaruhi hasil rekomendasi, dengan alpha = 0.3 memberikan rekomendasi dari anime populer dan banyak ditonton (seperti *Steins;Gate* dan *Great Teacher Onizuka*) dan alpha = 0.7 menghasilkan lebih banyak anime dengan genre serupa (khususnya Fantasy).

### Top-N Recommendation untuk User

Berikut top-5 rekomendasi untuk beberapa user dari berbagai pendekatan sistem rekomendasi:

#### Top-5 Rekomendasi untuk User ID 42635:

**Anime yang disukai: Santa Company (ID: 16381)**

1. **Content-Based Recommendation:**

<div>
<style scoped>
    .dataframe tbody tr th:only-of-type {
        vertical-align: middle;
    }

    .dataframe tbody tr th {
        vertical-align: top;
    }

    .dataframe thead th {
        text-align: right;
    }
</style>
<table border="1" class="dataframe">
  <thead>
    <tr style="text-align: right;">
      <th></th>
      <th>name</th>
      <th>genre</th>
      <th>similarity_score</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <th>4138</th>
      <td>The☆Doraemons: Strange, Sweets, Strange?</td>
      <td>Fantasy</td>
      <td>1.0</td>
    </tr>
    <tr>
      <th>4860</th>
      <td>The☆Doraemons: Mushimushi Pyonpyon Daisakusen!</td>
      <td>Fantasy</td>
      <td>1.0</td>
    </tr>
    <tr>
      <th>4955</th>
      <td>Ningyo</td>
      <td>Fantasy</td>
      <td>1.0</td>
    </tr>
    <tr>
      <th>5029</th>
      <td>Kudan</td>
      <td>Fantasy</td>
      <td>1.0</td>
    </tr>
    <tr>
      <th>5237</th>
      <td>Wolf Daddy</td>
      <td>Fantasy</td>
      <td>1.0</td>
    </tr>
  </tbody>
</table>
</div>

2. **Collaborative Filtering Recommendation (SVD):**

<div>
<style scoped>
    .dataframe tbody tr th:only-of-type {
        vertical-align: middle;
    }

    .dataframe tbody tr th {
        vertical-align: top;
    }

    .dataframe thead th {
        text-align: right;
    }
</style>
<table border="1" class="dataframe">
  <thead>
    <tr style="text-align: right;">
      <th></th>
      <th>name</th>
      <th>genre</th>
      <th>predicted_rating</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <th>0</th>
      <td>Hajime no Ippo: Mashiba vs. Kimura</td>
      <td>Comedy, Shounen, Sports</td>
      <td>7.400986</td>
    </tr>
    <tr>
      <th>1</th>
      <td>Hunter x Hunter: Greed Island</td>
      <td>Action, Adventure, Shounen, Super Power</td>
      <td>7.388801</td>
    </tr>
    <tr>
      <th>2</th>
      <td>Rurouni Kenshin: Meiji Kenkaku Romantan - Tsui...</td>
      <td>Action, Drama, Historical, Martial Arts, Roman...</td>
      <td>7.360450</td>
    </tr>
    <tr>
      <th>3</th>
      <td>Sakamichi no Apollon</td>
      <td>Drama, Josei, Music, Romance, School</td>
      <td>7.319329</td>
    </tr>
    <tr>
      <th>4</th>
      <td>Natsume Yuujinchou San</td>
      <td>Drama, Fantasy, Shoujo, Slice of Life, Superna...</td>
      <td>7.273238</td>
    </tr>
  </tbody>
</table>
</div>

3. **Hybrid Recommendation:**

<div>
<style scoped>
    .dataframe tbody tr th:only-of-type {
        vertical-align: middle;
    }

    .dataframe tbody tr th {
        vertical-align: top;
    }

    .dataframe thead th {
        text-align: right;
    }
</style>
<table border="1" class="dataframe">
  <thead>
    <tr style="text-align: right;">
      <th></th>
      <th>name</th>
      <th>genre</th>
      <th>hybrid_score</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <th>234</th>
      <td>Hajime no Ippo: Mashiba vs. Kimura</td>
      <td>Comedy, Shounen, Sports</td>
      <td>0.5000</td>
    </tr>
    <tr>
      <th>202</th>
      <td>Hunter x Hunter: Greed Island</td>
      <td>Action, Adventure, Shounen, Super Power</td>
      <td>0.4672</td>
    </tr>
    <tr>
      <th>21</th>
      <td>Rurouni Kenshin: Meiji Kenkaku Romantan - Tsui...</td>
      <td>Action, Drama, Historical, Martial Arts, Roman...</td>
      <td>0.3907</td>
    </tr>
    <tr>
      <th>2199</th>
      <td>Mouryou no Hako</td>
      <td>Mystery, Seinen, Supernatural, Thriller</td>
      <td>0.3895</td>
    </tr>
    <tr>
      <th>5143</th>
      <td>Kagewani</td>
      <td>Horror, Mystery, Supernatural, Thriller</td>
      <td>0.3651</td>
    </tr>
  </tbody>
</table>
</div>

#### Top-5 Rekomendasi untuk User ID 59643:

**Anime yang disukai: Mitsudomoe Special (ID: 9396)**

**1. Content-Based Recommendation:**

<div>
<style scoped>
    .dataframe tbody tr th:only-of-type {
        vertical-align: middle;
    }

    .dataframe tbody tr th {
        vertical-align: top;
    }

    .dataframe thead th {
        text-align: right;
    }
</style>
<table border="1" class="dataframe">
  <thead>
    <tr style="text-align: right;">
      <th></th>
      <th>name</th>
      <th>genre</th>
      <th>similarity_score</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <th>2145</th>
      <td>GJ-bu@</td>
      <td>Comedy, School, Slice of Life</td>
      <td>1.000000</td>
    </tr>
    <tr>
      <th>2974</th>
      <td>Azumanga Daioh: Gekijou Tanpen</td>
      <td>Comedy, School, Slice of Life</td>
      <td>1.000000</td>
    </tr>
    <tr>
      <th>1337</th>
      <td>Cross Road</td>
      <td>School, Slice of Life</td>
      <td>0.964861</td>
    </tr>
    <tr>
      <th>9232</th>
      <td>Kiniro Mosaic: Pretty Days</td>
      <td>Comedy, School, Slice of Life</td>
      <td>0.948116</td>
    </tr>
    <tr>
      <th>3766</th>
      <td>Isshuukan Friends.: Tomodachi to no Omoide</td>
      <td>Comedy, School, Slice of Life</td>
      <td>0.930666</td>
    </tr>
  </tbody>
</table>
</div>

**2. Collaborative Filtering Recommendation (SVD):**

<div>
<style scoped>
    .dataframe tbody tr th:only-of-type {
        vertical-align: middle;
    }

    .dataframe tbody tr th {
        vertical-align: top;
    }

    .dataframe thead th {
        text-align: right;
    }
</style>
<table border="1" class="dataframe">
  <thead>
    <tr style="text-align: right;">
      <th></th>
      <th>name</th>
      <th>genre</th>
      <th>predicted_rating</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <th>0</th>
      <td>Nichijou</td>
      <td>Comedy, School, Slice of Life</td>
      <td>8.273800</td>
    </tr>
    <tr>
      <th>1</th>
      <td>Nana</td>
      <td>Comedy, Drama, Music, Romance, Shoujo, Slice o...</td>
      <td>8.272223</td>
    </tr>
    <tr>
      <th>2</th>
      <td>Shingeki no Kyojin</td>
      <td>Action, Drama, Fantasy, Shounen, Super Power</td>
      <td>8.237465</td>
    </tr>
    <tr>
      <th>3</th>
      <td>Sakamichi no Apollon</td>
      <td>Drama, Josei, Music, Romance, School</td>
      <td>8.180293</td>
    </tr>
    <tr>
      <th>4</th>
      <td>Hunter x Hunter: Greed Island</td>
      <td>Action, Adventure, Shounen, Super Power</td>
      <td>8.066260</td>
    </tr>
  </tbody>
</table>
</div>

**3. Hybrid Recommendation:**

<div>
<style scoped>
    .dataframe tbody tr th:only-of-type {
        vertical-align: middle;
    }

    .dataframe tbody tr th {
        vertical-align: top;
    }

    .dataframe thead th {
        text-align: right;
    }
</style>
<table border="1" class="dataframe">
  <thead>
    <tr style="text-align: right;">
      <th></th>
      <th>name</th>
      <th>genre</th>
      <th>hybrid_score</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <th>97</th>
      <td>Nichijou</td>
      <td>Comedy, School, Slice of Life</td>
      <td>0.5000</td>
    </tr>
    <tr>
      <th>83</th>
      <td>Nana</td>
      <td>Comedy, Drama, Music, Romance, Shoujo, Slice o...</td>
      <td>0.4983</td>
    </tr>
    <tr>
      <th>86</th>
      <td>Shingeki no Kyojin</td>
      <td>Action, Drama, Fantasy, Shounen, Super Power</td>
      <td>0.4603</td>
    </tr>
    <tr>
      <th>323</th>
      <td>ef: A Tale of Melodies.</td>
      <td>Drama, Mystery, Romance, Supernatural</td>
      <td>0.4567</td>
    </tr>
    <tr>
      <th>114</th>
      <td>Sakamichi no Apollon</td>
      <td>Drama, Josei, Music, Romance, School</td>
      <td>0.3978</td>
    </tr>
  </tbody>
</table>
</div>

#### Top-5 Rekomendasi untuk User ID 45659:

**Anime yang disukai: Bakuman. 2nd Season (ID: 12365)**

**1. Content-Based Recommendation:**

<div>
<style scoped>
    .dataframe tbody tr th:only-of-type {
        vertical-align: middle;
    }

    .dataframe tbody tr th {
        vertical-align: top;
    }

    .dataframe thead th {
        text-align: right;
    }
</style>
<table border="1" class="dataframe">
  <thead>
    <tr style="text-align: right;">
      <th></th>
      <th>name</th>
      <th>genre</th>
      <th>similarity_score</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <th>87</th>
      <td>Bakuman. 2nd Season</td>
      <td>Comedy, Drama, Romance, Shounen</td>
      <td>1.000000</td>
    </tr>
    <tr>
      <th>184</th>
      <td>Bakuman.</td>
      <td>Comedy, Romance, Shounen</td>
      <td>0.930996</td>
    </tr>
    <tr>
      <th>367</th>
      <td>School Rumble Ni Gakki</td>
      <td>Comedy, Romance, School, Shounen</td>
      <td>0.845099</td>
    </tr>
    <tr>
      <th>464</th>
      <td>School Rumble</td>
      <td>Comedy, Romance, School, Shounen</td>
      <td>0.845099</td>
    </tr>
    <tr>
      <th>475</th>
      <td>Yakitate!! Japan</td>
      <td>Comedy, Shounen</td>
      <td>0.837512</td>
    </tr>
  </tbody>
</table>
</div>

**2. Collaborative Filtering Recommendation (SVD):**

<div>
<style scoped>
    .dataframe tbody tr th:only-of-type {
        vertical-align: middle;
    }

    .dataframe tbody tr th {
        vertical-align: top;
    }

    .dataframe thead th {
        text-align: right;
    }
</style>
<table border="1" class="dataframe">
  <thead>
    <tr style="text-align: right;">
      <th></th>
      <th>name</th>
      <th>genre</th>
      <th>predicted_rating</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <th>0</th>
      <td>Shingeki no Kyojin</td>
      <td>Action, Drama, Fantasy, Shounen, Super Power</td>
      <td>8.426322</td>
    </tr>
    <tr>
      <th>1</th>
      <td>Hunter x Hunter: Greed Island</td>
      <td>Action, Adventure, Shounen, Super Power</td>
      <td>8.133269</td>
    </tr>
    <tr>
      <th>2</th>
      <td>Eve no Jikan</td>
      <td>Sci-Fi, Slice of Life</td>
      <td>8.118078</td>
    </tr>
    <tr>
      <th>3</th>
      <td>Rurouni Kenshin: Meiji Kenkaku Romantan - Tsui...</td>
      <td>Action, Drama, Historical, Martial Arts, Roman...</td>
      <td>8.084152</td>
    </tr>
    <tr>
      <th>4</th>
      <td>Nana</td>
      <td>Comedy, Drama, Music, Romance, Shoujo, Slice o...</td>
      <td>8.043572</td>
    </tr>
  </tbody>
</table>
</div>


**3. Hybrid Recommendation:**

<div>
<style scoped>
    .dataframe tbody tr th:only-of-type {
        vertical-align: middle;
    }

    .dataframe tbody tr th {
        vertical-align: top;
    }

    .dataframe thead th {
        text-align: right;
    }
</style>
<table border="1" class="dataframe">
  <thead>
    <tr style="text-align: right;">
      <th></th>
      <th>name</th>
      <th>genre</th>
      <th>hybrid_score</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <th>86</th>
      <td>Shingeki no Kyojin</td>
      <td>Action, Drama, Fantasy, Shounen, Super Power</td>
      <td>0.5000</td>
    </tr>
    <tr>
      <th>4052</th>
      <td>Berserk (2016)</td>
      <td>Action, Adventure, Demons, Drama, Fantasy, Hor...</td>
      <td>0.4483</td>
    </tr>
    <tr>
      <th>198</th>
      <td>Berserk: Ougon Jidai-hen III - Kourin</td>
      <td>Action, Adventure, Demons, Drama, Fantasy, Hor...</td>
      <td>0.4379</td>
    </tr>
    <tr>
      <th>419</th>
      <td>Berserk: Ougon Jidai-hen II - Doldrey Kouryaku</td>
      <td>Action, Adventure, Demons, Drama, Fantasy, Hor...</td>
      <td>0.4379</td>
    </tr>
    <tr>
      <th>10924</th>
      <td>Berserk (2017)</td>
      <td>Action, Adventure, Demons, Drama, Fantasy, Hor...</td>
      <td>0.3954</td>
    </tr>
  </tbody>
</table>
</div>

## Evaluation

### 1. Evaluasi Model Content-Based Filtering
Evaluasi dilakukan menggunakan metrik yang sesuai untuk masing-masing pendekatan sistem rekomendasi.

=> Metrik yang Digunakan:

**a. Precision@10**

- Formula: Precision@K = (Jumlah item relevan dalam top-K) / K
- Cara Kerja: Mengukur proporsi item yang benar-benar relevan dari K rekomendasi teratas
- Hasil: 0.0140

**b. Genre Hit Ratio**

- Formula: Genre Hit Ratio = (Rekomendasi dengan genre sama) / (Total rekomendasi)
- Cara Kerja: Mengukur konsistensi genre antara anime seed dan rekomendasi
- Hasil: 1.0000 (100%)

**c. Coverage**

- Formula: Coverage = (Jumlah item unik yang direkomendasikan) / (Total item dalam katalog)
- Cara Kerja: Mengukur keberagaman rekomendasi dalam katalog
- Hasil: 0.0355 (3.55%)

=> Interpretasi Hasil:
- Precision@10: 0.0140
    -  Dari 10 anime yang direkomendasikan, rata-rata 0.14 anime benar-benar relevan
    - Nilai rendah ini normal untuk content-based filtering karena definisi "relevan" yang ketat
    - Mengindikasikan perlu perbaikan dalam feature engineering atau similarity metric

- Genre Hit Ratio: 1.0000
    - Excellent Performance: 100% rekomendasi mempertahankan konsistensi genre
    - Menunjukkan model sangat efektif dalam memahami karakteristik konten
    - Ideal untuk pengguna yang mencari anime dalam genre spesifik

- Coverage: 0.0355

    - Model hanya merekomendasikan 3.55% dari total katalog anime
    - Mengindikasikan diversity yang terbatas namun focused recommendations
    - Trade-off antara relevance dan diversity yang dapat diterima

### 2. Evaluasi Collaborative Filtering

=> Metrik yang Digunakan:

**a. RMSE (Root Mean Square Error)**

- Formula: RMSE = √(Σ(predicted_rating - actual_rating)²/N)
- Cara Kerja: Mengukur rata-rata error prediksi rating, memberikan penalti lebih besar untuk error besar

**b. MAE (Mean Absolute Error)**

- Formula: MAE = Σ|predicted_rating - actual_rating|/N
- Cara Kerja: Mengukur rata-rata absolute error, lebih robust terhadap outlier

=> Hasil Evaluasi:
- Model SVD:
    - RMSE: 1.3870
    - MAE: 1.0720

- Model KNN:
    - RMSE: 1.5625
    - MAE: 1.2196

=> Interpretasi Hasil:
- SVD Performance:
    - RMSE 1.3870: Acceptable untuk skala rating 1-10 (error ~14%)
    - MAE 1.0720: Rata-rata prediksi meleset 1.07 poin dari rating aktual
    - Status: GOOD - Memenuhi standar industri untuk recommender systems

- KNN Performance:

    - RMSE 1.5625: Higher error dibanding SVD (error ~16%)
    - MAE 1.2196: Rata-rata prediksi meleset 1.22 poin
    - Status: ACCEPTABLE - Masih dalam range yang dapat diterima namun inferior dibanding SVD

Perbandingan Model:

- SVD mengungguli KNN dalam kedua metrik
- Improvement: SVD memberikan 11.2% peningkatan RMSE dan 12.1% peningkatan MAE
- Rekomendasi: SVD dipilih sebagai model collaborative filtering utama

### 3. Analisis Komprehensif
- Perbandingan Metrik Evaluasi:

Model|Precision@10|Genre Hit Ratio|Coverage|RMSE|MAE|
|---|---|---|---|---|---|
Content-Based|0.0140|1.0000|0.0355|-|-
|SVD|-|-|-|1.3870|1.0720
KNN|-|-|-|1.5625|1.2196

![Visualisasi komprehensif hasil evaluasi semua metode](output9.png)

![Simple CF Comparison Chart](output10.png)

### 4. Kesimpulan Perbandingan Model

- Hasil Akhir Evaluasi Model:
    - Model collaborative filtering dengan performa terbaik adalah: SVD
    - Nilai RMSE dari model ini: 1.3870
    - Nilai MAE dari model ini: 1.0720

- Hasil Evaluasi Model Content-Based Filtering:
    - Precision@10: 0.0140
    - Genre Hit Ratio: 1.0000
    - Cakupan Rekomendasi (Coverage): 0.0355

### 5. Perbandingan Pendekatan dan Kesimpulan
**Kelebihan dan Kekurangan:**

Hasil Perbandingan Pendekatan Sistem Rekomendasi Anime:

1. Content-Based Filtering:
   - Precision@10: 0.0140
   - Genre Hit Ratio: 100.0% 
   - Coverage: 3.55%

   Kelebihan:
   - Perfect genre consistency dengan tingkat akurasi 100%
   - Excellent cold start handling untuk pengguna dan item baru
   - Rekomendasi yang transparan dan mudah dijelaskan
   - Performa stabil di semua pengguna tanpa bias data

   Kekurangan:
   - Serendipity terbatas karena rekomendasi cenderung predictable
   - Variasi rekomendasi kurang beragam dalam eksplorasi konten
   - Tergantung pada kualitas dan kelengkapan metadata

2. Collaborative Filtering (SVD):
   - RMSE: 1.3870
   - MAE: 1.0720

   Kelebihan:
   - Good rating prediction accuracy untuk personalisasi
   - Mampu menangkap pola preferensi pengguna yang kompleks
   - Scalable matrix factorization untuk dataset besar
   - Dapat menemukan hubungan tersembunyi antar item

   Kekurangan:
   - Cold start problem untuk pengguna atau item baru
   - Membutuhkan data rating yang cukup untuk performa optimal
   - Black-box approach yang sulit dijelaskan kepada pengguna

3. KNN Collaborative Filtering:
   - RMSE: 1.5625
   - MAE: 1.2196

   Kelebihan:
   - Algoritma sederhana dan mudah dipahami
   - Dapat menangani preferensi lokal dengan baik
   - Fleksibel dalam menentukan neighborhood

   Kekurangan:
   - Performa lebih rendah dibanding SVD pada dataset ini
   - Computational cost tinggi untuk dataset besar
   - Sensitif terhadap sparsity data

Model Terbaik Per Kategori:
--------------------------------------------------
- Genre Consistency: Content-Based (100.0%)
- Rating Prediction: SVD (RMSE: 1.3870)
- Diversity: Content-Based (3.55% coverage)
- Explainability: Content-Based
-  Personalization: SVD

Rekomendasi Deployment Strategy:
--------------------------------------------------
1. PRIMARY: Content-Based untuk new users & genre-based discovery
   - Ideal untuk onboarding pengguna baru
   - Perfect untuk sistem yang memprioritaskan konsistensi genre

2. SECONDARY: SVD untuk personalized rating predictions
   - Gunakan setelah pengguna memiliki history rating yang cukup
   - Optimal untuk rekomendasi yang lebih personal dan akurat

3. FUTURE: Hybrid system dengan weighted combination
   - Alpha ~0.7 untuk Content-Based, ~0.3 untuk SVD
   - Menggabungkan keunggulan kedua pendekatan

4. MONITORING: A/B testing untuk optimasi performa berkelanjutan
   - Track user engagement dan satisfaction metrics
   - Continuous improvement berdasarkan feedback pengguna

**Kesimpulan:**
Content-Based approach direkomendasikan sebagai solusi utama untuk sistem rekomendasi anime
karena memberikan konsistensi genre yang perfect, handling cold-start yang excellent,
dan transparansi rekomendasi yang tinggi. SVD dapat diintegrasikan sebagai layer tambahan
untuk meningkatkan personalisasi setelah pengguna memiliki sufficient rating history.

## Referensi

[1] Grand View Research, "Anime Market Size, Share & Trends Analysis Report By Type, By Region, And Segment Forecasts, 2022-2030," 2022.

[2] Nielsen, "The Streaming Wars: Subscription Fatigue and Too Much Content," Nielsen Insights, 2019.

[3] C. A. Gomez-Uribe and N. Hunt, "The Netflix Recommender System: Algorithms, Business Value, and Innovation," ACM Transactions on Management Information Systems, vol. 6, no. 4, pp. 1-19, 2015.