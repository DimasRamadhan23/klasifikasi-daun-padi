# Klasifikasi Penyakit Daun Padi

Website statis (HTML, CSS, JavaScript) untuk mendeteksi penyakit daun padi dari foto.
Model ResNet-50 dari notebook [notebook/Rice_Leaf_Disease.ipynb](notebook/Rice_Leaf_Disease.ipynb) dijalankan
**langsung di browser** dengan TensorFlow.js, jadi tidak perlu server Python dan foto tidak dikirim ke mana pun.

---

## 1. Struktur folder

```
Klasifikasi Penyakit Daun Padi/
├── README.md                        # dokumen ini
│
├── notebook/
│   └── Rice_Leaf_Disease.ipynb      # notebook penelitian (patokan), dijalankan di Google Colab
│
├── model_final/                     # model FINAL dari notebook (sumber konversi), tidak masuk git
│   ├── resnet50_daun_padi.keras     # ±217 MB
│   └── class_names.json             # urutan kelas: ["blast", "blight", "tungro"]
│
├── website/                         # ← seluruh website ada di sini
│   ├── index.html                   # halaman Beranda
│   ├── deteksi.html                 # halaman Deteksi (unggah foto + hasil)
│   ├── penyakit.html                # halaman info 3 penyakit
│   ├── tentang.html                 # halaman Tentang Model
│   │
│   ├── css/
│   │   └── style.css                # semua gaya tampilan (terang & gelap, responsif)
│   │
│   ├── js/
│   │   ├── main.js                  # dipakai semua halaman: menu ponsel, tanda halaman aktif
│   │   ├── data-penyakit.js         # data ringkas tiap penyakit untuk hasil deteksi
│   │   └── deteksi.js               # memuat model TF.js, prediksi, Grad-CAM, tampilkan hasil
│   │
│   ├── assets/
│   │   └── img/
│   │       └── logo.svg             # logo & favicon
│   │
│   └── model/                       # model TensorFlow.js (hasil konversi)
│       ├── README.md
│       ├── model.json               # ← dibuat oleh tools/konversi_model.py
│       ├── group1-shard*of*.bin     # ← bobot model (±96 MB total)
│       └── metadata.json            # ← daftar kelas + versi model (nama cache)
│
├── tools/
│   ├── konversi_model.py            # konversi .keras → TensorFlow.js
│   ├── uji_silang.py                # prediksi Keras persis seperti notebook, untuk uji silang
│   └── requirements.txt             # dependensi kedua skrip
│
└── .github/workflows/pages.yml      # publikasi otomatis folder website/ ke GitHub Pages
```

## 2. Halaman

| File | Halaman | Isi |
|---|---|---|
| `index.html` | Beranda | Judul dan penjelasan singkat, tombol "Mulai deteksi", 3 langkah cara kerja, kartu 3 penyakit (tautan ke `penyakit.html`). |
| `deteksi.html` | Deteksi | Area unggah (klik / seret dan lepas / tempel Cmd+V), tips foto, lalu hasil: nama penyakit, % keyakinan, citra 224×224, heatmap Grad-CAM, probabilitas 3 kelas, gejala dan penanganan. |
| `penyakit.html` | Penyakit | Satu bagian per penyakit (`#blast`, `#blight`, `#tungro`): penyebab, cara penyebaran, gejala, penanganan umum. |
| `tentang.html` | Tentang | Metrik performa, arsitektur, dataset, hasil per kelas, penjelasan Grad-CAM, batasan model. |

Semua halaman memakai **header** (logo + menu: Beranda, Deteksi, Penyakit, Tentang) dan **footer**
(catatan bahwa website ini alat bantu, bukan pengganti diagnosis ahli) yang sama.

## 3. Fungsi tiap file CSS & JS

**`css/style.css`** dibagi menjadi beberapa bagian bernomor:
1. Variabel warna (`:root`), dengan versi gelap otomatis lewat `prefers-color-scheme`
2. Dasar (font, tautan, `.wrap`)
3. Header & navigasi (menu berubah jadi tombol ☰ di layar ≤ 640px)
4. Komponen umum (`.card`, `.btn`, `.banner`, `.tag`)
5. Beranda, 6. Deteksi, 7. Penyakit, 8. Tentang
9. Footer
10. Responsif (titik henti 900px dan 640px)

**`js/main.js`** buka/tutup menu di ponsel, menandai menu halaman aktif, dan mengisi tahun di footer.

**`js/data-penyakit.js`** berisi objek `window.DATA_PENYAKIT` dengan kunci `blast`, `blight`, `tungro`
(harus sama dengan `classes` di `model/metadata.json`). Setiap entri berisi nama, nama latin, jenis, ringkasan, gejala, dan penanganan.

**`js/deteksi.js`** menjalankan alur deteksi:
1. Memuat `model/metadata.json` dan `model/model.json` diam-diam di latar belakang (tanpa indikator).
   File model disimpan di Cache Storage browser dengan nama `model-padi-<versi>`, jadi hanya kunjungan
   pertama yang mengunduh. Jika tombol Analisis ditekan sebelum model siap, tombol menunggu ("Menyiapkan…").
2. Menerima foto JPG/PNG maksimum 10 MB.
3. Preprocessing **sama dengan notebook**: decode RGB tanpa konversi profil warna dan **tanpa rotasi EXIF**
   (seperti `tf.io.decode_image`) → `resizeBilinear` 224×224 (tanpa menjaga rasio).
4. `model.execute({citra}, ["probabilities", "gradcam"])`.
5. Menggambar citra dan overlay Grad-CAM (colormap *jet*, alpha 0,45) ke `<canvas>`.
6. Menampilkan probabilitas, peringatan bila keyakinan < 70%, serta info penyakit.

Pustaka luar hanya satu: **TensorFlow.js 4.22.0** dari CDN jsDelivr (dimuat di `deteksi.html`).

## 4. Model TensorFlow.js

`tools/konversi_model.py` mengubah `resnet50_daun_padi.keras` menjadi model TF.js dengan:

- **Input** `citra`: `[1, 224, 224, 3]`, piksel 0–255. `preprocess_input` ResNet-50 sudah ada di dalam model.
- **Output** `probabilities`: `[1, 3]`, probabilitas softmax.
- **Output** `gradcam`: `[1, 224, 224, 1]`, heatmap 0–1 di layer `conv5_block3_out` untuk kelas teratas.

Grad-CAM dihitung di dalam model memakai turunan analitik kepala klasifikasi
(GAP → Dense ReLU → Dense Softmax). Skrip memeriksa otomatis bahwa hasilnya sama dengan
Grad-CAM `GradientTape` di notebook sebelum menyimpan. Bobot disimpan dalam float32 penuh (±96 MB, bawaan skrip)
agar hasil sama dengan Keras; `--float16` mengubah 21 dari 500 prediksi dataset, jadi tidak dipakai.

## 5. Cara menyiapkan model

1. Unduh `resnet50_daun_padi.keras` dan `class_names.json` dari Google Drive
   (`MyDrive/PROJECT/hasil_skripsi/`), lalu simpan di folder `model_final/`.
2. Pasang dependensi konversi (Python 3.10–3.12):
   ```bash
   python3 -m venv .venv
   source .venv/bin/activate
   pip install -r tools/requirements.txt
   pip install --no-deps tensorflowjs==4.22.0
   ```
3. Jalankan konversi:
   ```bash
   python tools/konversi_model.py \
     --model model_final/resnet50_daun_padi.keras \
     --classes model_final/class_names.json \
     --out website/model
   ```
   Skrip memeriksa sendiri bahwa Grad-CAM-nya sama dengan notebook, lalu mengganti isi `website/model/`
   (termasuk `versi` di `metadata.json`, sehingga cache browser pengunjung ikut diperbarui).

## 6. Cara menjalankan website

Website **harus dibuka lewat server lokal**, bukan klik dua kali file HTML, karena browser memblokir
pemuatan model dari `file://`. Pilih salah satu:

- **VS Code:** pasang ekstensi *Live Server*, klik kanan `website/index.html` → **Open with Live Server**.
- **Terminal:**
  ```bash
  cd website
  python3 -m http.server 8000
  ```
  lalu buka http://localhost:8000.

Untuk dipublikasikan, folder `website/` bisa langsung diunggah ke hosting statis seperti
GitHub Pages, Netlify, atau Vercel.

## 7. Uji silang website ↔ notebook

Gunakan 3–5 foto. **Paling ideal pakai PNG** (lihat catatan JPEG di bawah); foto JPEG juga boleh.

1. **Notebook/Keras.** Jalankan dari folder proyek:
   ```bash
   source .venv/bin/activate
   python tools/uji_silang.py foto1.jpg foto2.jpg foto3.png
   ```
   Skrip memakai `load_img`, `preprocess_input`, dan `gradcam` yang disalin persis dari notebook, lalu
   mencetak kelas prediksi, probabilitas 3 kelas, dan titik puncak Grad-CAM (x, y pada citra 224×224).
   Hasilnya sama dengan sel **"17. Prediksi Citra Baru"** di notebook, jadi boleh juga mengunggah foto yang sama di sana.
2. **Website.** Jalankan website (bagian 6), buka halaman **Deteksi**, unggah foto yang sama, klik **Analisis**,
   lalu catat nama penyakit dan persentase ketiga kelas.
3. **Bandingkan.** Untuk tiap foto, catat dalam tabel:

   | Foto | Kelas notebook | Kelas website | % notebook | % website | Selisih |
   |---|---|---|---|---|---|

   - **Kelas prediksi harus sama.**
   - **PNG:** persentase harus sama persis (hingga 1 angka desimal).
   - **JPEG:** selisih kecil (umumnya ≤ 0,5 poin persen) masih wajar, lihat catatan di bawah.
   - **Grad-CAM:** area merah di website berada di sekitar titik puncak yang dicetak skrip.
     Koordinat (0, 0) adalah pojok kiri atas citra 224×224 di kolom "Citra masukan".

Hasil uji pada 5 foto (Chrome, model sebelumnya): kelas sama 5/5, persentase JPEG berbeda 0,1–0,3 poin.
Jika piksel hasil decode disamakan, selisih probabilitas ≤ 3×10⁻⁷ dan Grad-CAM ≤ 1,3×10⁻⁵ (identik).

## 8. Catatan

- Model hanya mengenal 3 kelas (blast, blight, tungro). Foto daun sehat tetap akan diberi salah satu label,
  karena itu ada peringatan keyakinan rendah.
- Versi web memakai bobot float32 dan membaca piksel tanpa konversi profil warna dan tanpa rotasi EXIF,
  sama seperti `tf.io.decode_image` di notebook.
- **Perbedaan decode JPEG (diketahui dan diterima).** `tf.io.decode_image` di notebook memakai mode DCT
  `INTEGER_FAST` milik libjpeg-turbo, sedangkan browser selalu memakai mode akurat dan tidak bisa diatur.
  Akibatnya sebagian piksel JPEG berbeda 1–6 level (dari 255), sehingga persentase di website bisa berbeda
  sekitar 0,1–0,5 poin dari notebook. Kelas prediksi pada uji 5 foto tetap sama. Foto PNG tidak terpengaruh.
  Mode `INTEGER_FAST` juga bisa memberi hasil sedikit berbeda antar-prosesor (mis. Colab Intel vs Mac ARM).
- Pemuatan pertama mengunduh ±96 MB. Setelah itu model diambil dari Cache Storage browser; cache otomatis
  diganti jika `versi` di `metadata.json` berubah (diisi oleh `tools/konversi_model.py`).
