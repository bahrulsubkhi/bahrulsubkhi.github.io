# AI Quest · Desa Cerdas
Mini Project PEKERTI — M. Bahrul Subkhi, Informatika, Universitas PGRI Jombang.

## Publikasi GitHub Pages
1. Salin folder `ai-quest` (HTML, JS, CSS, marker) ke root repository `bahrulsubkhi.github.io`. Folder `worker/`, `tests/`, dan dokumen tidak perlu dipublikasikan.
2. Commit dan push. Buka `https://bahrulsubkhi.github.io/ai-quest/` setelah Pages selesai deploy. URL tersebut target, bukan URL yang telah diverifikasi.
3. Jalankan dari HTTPS (jangan `file://` untuk AR). Klik Lihat marker untuk membuka marker.html, lalu tampilkan pada perangkat lain atau cetak (pola berukuran sekitar 10 cm). Izinkan kamera, arahkan ke marker. Marker dibuat sendiri dengan pola asimetris dan file pattern ARToolKit. Deteksi kamera wajib diuji pada perangkat nyata.
4. VR: buka vr.html, gunakan WASD dan drag mouse, atau tombol sudut pandang/jelajahi. Headset WebXR yang kompatibel dapat masuk mode immersive melalui tombol VR A-Frame. Mode desktop merupakan eksplorasi 3D, bukan bukti headset VR telah diuji.

## GenAI (pilih satu)
**Pilihan A — default, tanpa konfigurasi**: buka halaman melalui GitHub Pages atau localhost, klik Buat misi AI. Puter.js memanggil model AI cloud tanpa API key, unduhan model atau backend sendiri. Izinkan pop-up dan masuk ke akun Puter jika diminta. Penggunaan mengikuti kuota/biaya akun pengguna. Aplikasi mengirim prompt skenario fiktif, bukan data mahasiswa. Jika gagal, latihan manual tetap tersedia dan tidak dilabeli GenAI. Dokumentasi: https://docs.puter.com/AI/chat/.

**Pilihan B — disarankan untuk link penilai lintas perangkat**: aktifkan Cloudflare Workers AI dengan Worker kecil yang disertakan. Tidak menyimpan API key di GitHub. Dibutuhkan akun Cloudflare dan otorisasi pengguna; penggunaan tunduk pada kuota/biaya layanan.

```sh
cd ai-quest/worker
npx wrangler login
npx wrangler deploy
```

Pastikan binding AI dan RATE_LIMITER terbuat. Jika namespace ID bentrok, pilih ID unik. Isi `window.AI_ENDPOINT` di `config.js` dengan URL HTTPS worker hasil deployment, commit ulang. CORS mengizinkan origin GitHub Pages pengguna dan localhost:8000. Worker menggunakan prompt tetap dan membatasi permintaan per IP; origin bukan autentikasi. Pantau kuota/biaya dan batasi akses bila diperlukan. Endpoint demo ini tidak menyimpan data mahasiswa, tetapi layanan AI dapat memiliki log sesuai kebijakan platform. Jangan kirim data pribadi.

Tes tombol GenAI minimal 2 kali. Harus menghasilkan misi berbeda yang valid, dan label sumber harus GenAI. Model menghasilkan JSON misi, bobot, dan jalan ditutup; program memvalidasi skema dan keterhubungan sebelum mengganti graf. Latihan manual selalu dilabeli non-GenAI. Bila model tidak menghasilkan JSON valid, klik ulang. Tidak mengirim hasil latihan ke AI.

## Tes lokal
```sh
cd ai-quest
python -m http.server 8000
# buka http://localhost:8000
node tests/graph.test.cjs
```

BFS/DFS memakai urutan tetangga alfabetis dan menandai saat masuk frontier. A* menggunakan heuristik konsisten `h = jarak lurus ke tujuan × minimum(bobot sisi terbuka/jarak sisi)`; graph undirected berbobot positif. Data desa fiktif, bukan peta Jombang nyata. Semua bobot adalah unit biaya simulasi. AR dan VR memuat kondisi terakhir dari localStorage di origin yang sama.

## UAT sebelum mengumpulkan
- [ ] URL GitHub Pages dapat dibuka publik tanpa login.
- [ ] Uji marker dan kamera smartphone, verifikasi objek 3D serta rute.
- [ ] Uji eksplorasi 3D desktop dan immersive VR jika headset tersedia.
- [ ] Uji GenAI aktual (bukan manual), dua skenario, periksa label sumber.
- [ ] Uji perubahan awal/tujuan, bobot dan jalan ditutup; bandingkan hasil ketiga algoritma.
- [ ] Uji narasi suara, kuis dan responsivitas di perangkat target.
- [ ] Coba 15–20 menit dengan pengguna baru, perbaiki bila diperlukan.
- [ ] Pastikan URL di laporan PDF benar-benar aktif.

Referensi implementasi: https://ar-js-org.github.io/AR.js-Docs/marker-based/ ; https://aframe.io/ ; https://developer.chrome.com/docs/ai/prompt-api ; https://developers.cloudflare.com/workers-ai/configuration/bindings/ .
