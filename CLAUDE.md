# Aturan project

## Mengecek hasil website
- Jangan membuka Chrome atau browser otomatis apa pun (Chrome headless, Playwright,
  DevTools, Puppeteer, dll.) untuk mengecek hasil.
- Kalau perlu menampilkan hasil, cukup jalankan:
  `open -a Safari "https://dimasramadhan23.github.io/klasifikasi-daun-padi/"`
  atau tulis link-nya di chat, nanti pengguna membukanya sendiri.
- Perubahan baru tampil di situs setelah commit + push ke `main` dan workflow
  GitHub Pages selesai.

## Cache CSS/JS
- Setiap mengubah `website/css/` atau `website/js/`, naikkan nilai `?v=` pada
  tag `<link>`/`<script>` di semua halaman HTML (index, deteksi, penyakit, tentang),
  supaya Safari tidak memakai salinan lama dari cache.
