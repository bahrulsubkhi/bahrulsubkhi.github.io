# Hasil pengujian prototipe
- PASS Node: 9.216 perbandingan A* terhadap UCS pada 256 konfigurasi penutupan jalan berbobot positif dan 36 pasangan simpul, termasuk kondisi tanpa rute; validasi skenario dan kasus dasar.
- PASS Chromium (DOM inline karena navigasi lokal diblokir): simulasi, tabel pembanding, pengubahan jalan, reset, latihan manual, kuis 3/3, layout viewport 1440 dan 390 px; mock localStorage dan mock respons endpoint AI; penanganan AI tidak tersedia. Tidak ada JavaScript page error selama skenario pengujian tersebut.
- PASS syntax check JavaScript (Node).
- PENDING: hosting GitHub Pages, CDN A-Frame/AR.js, kamera dan deteksi marker, headset WebXR, narasi suara aktual, model AI aktual, CORS/rate limiting Worker produksi, uji durasi bersama pengguna. Tes mock bukan bukti inferensi GenAI.
