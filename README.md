# IF5152 Computer Vision, Proyek Akhir Individu

- Nama: A. A. Gede Angga Dwipradipta  
- NIM / LMS: 23525024  
- Kartu: K08, MobileNetV2 (IMAGENET1K\_V1), 128×128, augmentasi training: Gaussian blur dan rotasi

## Ringkasan

Pengaruh augmentasi blur dan rotasi terhadap ketahanan klasifikasi CIFAR-10 pada MobileNetV2 beku dengan data terbatas. Backbone dibekukan, fitur 1280 dimensi disimpan di cache, dan hanya `Linear(1280, 10)` yang dilatih. Terdapat 4 eksperimen (E1–E4) × 3 seed (11, 22, 33\) \= 12 run, masing-masing diuji pada 7 kondisi test (84 baris metrik).

## Tautan cache fitur (Google Drive, viewer)

[https\://drive.google.com/drive/folders/1PEbGqS669oz4Y9BlquS4NbUrUIsgXFrL?usp=sharing](https://drive.google.com/drive/folders/1PEbGqS669oz4Y9BlquS4NbUrUIsgXFrL?usp=sharing)  Cache tidak ada di ZIP. Berkas cache tetap dicantumkan di `checksums.sha256` (38 berkas `.npz` di bawah `23525024_FinalCV_cache/`).

## Isi paket

| Berkas | Fungsi |
| :---- | :---- |
| notebook\_colab.ipynb | Notebook dengan mode TRAIN dan VERIFY (hasil jalan mode VERIFY) |
| report\_ieee.pdf | Laporan IEEE |
| split\_manifest.csv | Pembagian data, tiap sampel punya `sample_id` |
| experiment\_manifest.csv | 12 run: konfigurasi, epoch terbaik, path checkpoint |
| metrics.csv | 84 baris metrik test |
| predictions.csv | 84.000 baris prediksi dan probabilitas, dapat dipetakan ke `sample_id` |
| environment.json | Versi library, CPU/GPU, waktu mulai dan selesai |
| checksums.sha256 | SHA-256 notebook, manifest, checkpoint, dan cache |
| checkpoints/ | 12 checkpoint head dan 3 bobot awal (`init/`) |
| logs/ | Log sesi dan log training per run |
| figures/ | Tabel 1–4 dan Gambar 5–9 (nomor mengikuti spesifikasi), dua gambar pendukung, dan CSV analisis |

## Pemetaan gambar laporan ke berkas

| Laporan | Berkas di `figures/` |
| :---- | :---- |
| Gambar 1 (kurva training) | gambar\_6\_kurva\_training.png |
| Gambar 2 (ΔF1) | gambar\_5\_delta\_f1.png |
| Gambar 3 (confusion matrix) | gambar\_7\_confusion\_matrix.png |
| Gambar 4 (empat sampel) | potongan dari gambar\_8\_dua\_belas\_sampel.png |
| Gambar 5 (contoh kesalahan) | gambar\_9\_contoh\_kesalahan.png (tata letak ulang, isi sama) |
| Tabel I (konfigurasi) | tabel\_2\_konfigurasi.csv (jumlah sampel per kelas: tabel\_1\_jumlah\_sampel.csv) |
| Tabel III | tabel\_3\_hasil\_bersih.csv |
| Tabel IV | tabel\_4\_macro\_f1\_tujuh\_kondisi.csv |

## Cara menjalankan

1. Buka `notebook_colab.ipynb` di Google Colab dan atur `MODE` di Sel 2\.  
2. `MODE = "TRAIN"` mengekstrak fitur, melatih 12 run, dan menulis semua artefak ke Drive.  
3. `MODE = "VERIFY"` memuat cache dan checkpoint, menghitung ulang prediksi dan metrik tanpa training, lalu membandingkannya dengan `predictions.csv` dan `metrics.csv` (toleransi 1e-5 untuk probabilitas dan 1e-6 untuk metrik). Mode ini tidak menulis berkas apa pun.  
4. Berkas di ZIP adalah hasil run mode VERIFY. Hasilnya: label dan prediksi berbeda \= 0, selisih probabilitas maksimum 5.0e-09, selisih metrik maksimum 8.3e-17.

Batas VERIFY: mode ini tidak membuktikan bahwa training dari nol atau ekstraksi fitur ulang akan menghasilkan nilai yang persis sama. Cache dan checkpoint dimuat dari hasil sebelumnya.

## Asumsi dan Pilihan Implementasi

Hal-hal berikut tidak ditetapkan secara eksplisit oleh spesifikasi, sehingga diputuskan sendiri dan dicatat agar hasil dapat direproduksi.

1. Augmentasi kartu K08 diterapkan berantai pada setiap citra train: Gaussian blur lebih dulu, lalu rotasi. Urutan mengikuti urutan pada kartu. Kedua operasi selalu dikenakan, tidak dipilih acak salah satu.  
2. Parameter augmentasi ditarik dari satu generator `numpy.random.default_rng(2026 + original_index)` per citra. Penarikan mengikuti urutan operasi pada kartu: σ blur, lalu sudut rotasi. Brightness tidak ditarik karena tidak ada pada kartu K08.  
3. Gaussian blur memakai `torchvision.transforms.functional.gaussian_blur` dengan kernel 5×5 dan σ yang sama untuk kedua sumbu. Nilai σ pada kondisi uji blur ringan dan blur sedang masing-masing 0.6 dan 1.2.  
4. Sudut rotasi positif berarti berlawanan arah jarum jam (konvensi `torchvision.transforms.functional.rotate`). Interpolasi bilinear, area kosong akibat rotasi diisi nol (hitam), dan ukuran citra tetap 128×128.  
5. Fitur diambil dari keluaran `model.features(x)` MobileNetV2 yang diratakan dengan global average pooling menjadi vektor 1280 dimensi (float32). Backbone dibekukan dan dalam mode eval.  
6. Ekstraksi fitur dijalankan di GPU (Tesla T4), sedangkan training dan evaluasi classification head dijalankan di CPU. Perbedaan numerik kecil antar perangkat keras mungkin muncul pada ekstraksi fitur. Hasil training dari fitur yang sudah tersimpan deterministik pada seed yang sama.  
7. Bobot awal classification head dibuat dengan `nn.Linear` bawaan setelah seed direset (`set_seed(seed)` lalu `make_head()`). Head awal yang sama dipakai oleh semua eksperimen pada seed yang sama, dan disimpan di `checkpoints/`.  
8. Untuk confusion matrix dan contoh kualitatif (Gambar 7 sampai 9 pada notebook), dipakai model E4 seed 11\. Seed 11 memang ditetapkan untuk confusion matrix, tetapi pemilihan E4 untuk contoh kualitatif adalah pilihan penulis.  
9. Pemilihan 12 contoh uji dan enam kesalahan pertama pada gambar kualitatif mengikuti urutan `sample_id`, tanpa pemilihan manual atau pemilihan kasus yang menguntungkan.  
10. Mode VERIFY pada notebook tidak melatih ulang dan tidak mengekstrak ulang fitur. Mode ini memuat cache, checkpoint, dan CSV, lalu menghitung ulang prediksi dan metrik untuk dicocokkan dengan CSV. Reproduksi dari nol hanya dicakup oleh mode TRAIN.

## Hasil negatif

Augmentasi tidak menaikkan macro-F1 bersih (−0.0055 pada 250 citra dan −0.0064 pada 1000 citra) dan manfaatnya tidak berpindah ke gangguan penggelapan. Hasil ini dilaporkan apa adanya.

## Penggunaan AI

Dalam penyusunan proyek dan laporan ini, alat kecerdasan buatan (AI) digunakan secara terbatas sebagai asisten diskusi, referensi teknis, dan penyunting bahasa. Seluruh perancangan arsitektur, eksekusi eksperimen, analisis data, serta keputusan akhir sepenuhnya dilakukan oleh penulis.

\| Alat \| Tujuan \| Bagian yang dibantu \| Peran penulis \|

\|---\|---\|---\|---\|

\| Claude (Anthropic) \| Diskusi konsep teknis, referensi sintaks, dan saran *debugging* saat menemui kendala kode \| Visualisasi, Preprocessing, Augmentasi, dan Pelatihan Head \| Merancang alur kerja utama, menulis dan mengeksekusi seluruh kode notebook secara mandiri, melakukan *troubleshooting* akhir, serta memvalidasi keluaran model \|

\| Claude (Anthropic) \| Saran perbaikan tata bahasa (*proofreading*), struktur kalimat akademik, dan *brainstorming* kerangka penulisan \| Pendahuluan, Tinjauan Pustaka, Pembahasan, Keterbatasan, Kesimpulan \| Menyusun gagasan utama dan argumen ilmiah, menulis draf inti, memverifikasi akurasi klaim terhadap referensi dan data eksperimen, serta menyusun dan menyunting versi final di Overleaf \|

\| Claude (Anthropic) \| Rekomendasi variasi kalimat untuk memperjelas narasi interpretasi grafik \| Sel ringkasan analisis dan catatan tiap gambar (Gambar 5 sampai 9\) \| Melakukan analisis kuantitatif dan kualitatif secara mandiri, mengekstrak temuan utama dari CSV dan log, mengoreksi ketidakakuratan interpretasi AI, serta merumuskan kesimpulan analisis akhir \|

\| Claude (Anthropic) \| Bantuan *cross-check* konsistensi penulisan angka dan saran penyelesaian eror kompilasi LaTeX \| Verifikasi angka laporan dan pemformatan dokumen \| Mengolah data mentah, melakukan audit dan validasi akhir atas seluruh angka pada tabel/teks terhadap hasil eksperimen asli, serta mengelola kompilasi dokumen \|

\| Claude (Anthropic) \| Penyusunan templat struktur dokumentasi standar \| Paket pengumpulan (README, CHANGELOG, requirements.txt, panduan checksum) \| Menentukan spesifikasi dependensi, mengisi seluruh detail teknis proyek, menghasilkan dan memverifikasi nilai *hash/checksum*, serta mengemas direktori final \|

Seluruh angka telah dicocokkan dengan `metrics.csv`, `predictions.csv`, dan log.