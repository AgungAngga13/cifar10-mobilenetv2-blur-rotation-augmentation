# CHANGELOG

Riwayat pengerjaan Proyek Akhir Individu IF5152 (23525024, kartu K08).
Tanggal adalah tanggal kerja sebenarnya. Tahap mengikuti target pada timeline tugas.

## Tahap 1: split, preprocessing, backbone, dan uji cache (mulai 18 Nov 2026)
- Membuat split CIFAR-10 per kelas (train-full 100, train-limited 25, val 50, test 100) dan menyimpan `split_manifest.csv`.
- Menyiapkan preprocessing 128×128 dan backbone MobileNetV2 IMAGENET1K_V1 yang dibekukan.
- Menguji ekstraksi fitur dan penyimpanan cache pada sampel kecil.

## Tahap 2: semua cache dan E1 sampai E4 (sesi pada 18 sampai 21 Nov 2026)
- Mengekstrak 9.500 vektor fitur ke 38 chunk `.npz`, termasuk tujuh kondisi uji.
- Melatih E1 sampai E4 dengan seed 11, 22, 33 (12 checkpoint, 3 init head) dan menyimpan log training di `logs/`.
- Membuat `experiment_manifest.csv`.

## Tahap 3: evaluasi tujuh kondisi (sampai 21 Nov 2026)
- Menghasilkan `predictions.csv` (84.000 baris) dan `metrics.csv` (84 baris).
- Membuat Tabel 1 sampai 4 dan Gambar 5 sampai 9 pada notebook.

## Tahap 4: audit dan pengumpulan final
- 25 Nov 2026: menjalankan mode VERIFY. Prediksi dan metrik dihitung ulang dan cocok dengan CSV (selisih probabilitas maksimum 5.0e-09, selisih metrik maksimum 8.3e-17).
- 26 Nov 2026: menyusun laporan IEEE.
- 27 Nov 2026:
  - Menambahkan sel markdown ringkasan analisis dan catatan tiap gambar pada notebook. Setiap angka dicocokkan dengan CSV dan log, dan beberapa kesalahan interpretasi diperbaiki sebelum versi akhir.
  - Merevisi laporan (bahasa, tata letak) dan membangun PDF akhir.
  - Menambahkan SHA-256 notebook ke `checksums.sha256` (total 59 entri).
  - Membagikan cache fitur lewat Google Drive (tautan di README).
  - Merakit ZIP dan merekam video.

## Catatan
- Notebook akhir berada dalam mode VERIFY. Mode TRAIN menghasilkan ulang artefak dan tidak dijalankan ulang setelah hash dihitung.
- Tidak ada perubahan pada CSV, checkpoint, atau cache setelah checksum dibuat.