# Naskah Presentasi (Skrip Bicara) — Sign Language Alphabet Translator (ASL)

**Mata Kuliah:** Computer Vision — Dr. Fuzy Yustika Manik, S.Kom., M.Kom  
**Kelompok:** Gilbeth Immanuel Samosir, Hilmy Hawari, Muhammad Dzaky Aulia Akbar, Aska Skata, Lois Pranata Sembiring  
**Estimasi Total Durasi:** ± 11–13 menit (17 slide, ~35–45 detik per slide)  
**Tips:** Naskah per slide ini juga sudah dimasukkan langsung ke **Speaker Notes (Presenter View)** pada file `Presentasi_ASL_Translator_Final.pptx`.

---

## Slide 1 — Cover Proyek
**Penyaji:** Gilbeth *(± 25 detik)*

> Selamat pagi/siang Ibu Dr. Fuzy Yustika Manik dan teman-teman sekalian.  
> Kami dari kelompok proyek Computer Vision Program Studi S-1 Ilmu Komputer USU yang beranggotakan saya Gilbeth Immanuel Samosir, bersama Hilmy Hawari, Muhammad Dzaky Aulia Akbar, Aska Skata, dan Lois Pranata Sembiring.  
> Hari ini kami akan mempresentasikan hasil proyek kami yang berjudul **"Sign Language Alphabet Translator: Pengenalan Alfabet ASL Berbasis Computer Vision melalui Perbandingan MediaPipe Hands + MLP dan MobileNetV3-Small"**.

---

## Slide 2 — Latar Belakang dan Rumusan Masalah
**Penyaji:** Gilbeth *(± 40 detik)*

> Proyek ini berangkat dari permasalahan nyata di sekitar kita. Bahasa isyarat merupakan sarana komunikasi utama bagi jutaan penyandang tunarungu di dunia, namun sebagian besar masyarakat umum belum memahaminya. Oleh karena itu, teknologi Computer Vision yang ringan dan mampu menerjemahkan alfabet isyarat secara real-time berpotensi menjadi jembatan komunikasi awal.  
> Namun, pengenalan alfabet lewat webcam punya beberapa tantangan: latar belakang dan pencahayaan selalu berubah, beberapa huruf bentuknya sangat mirip seperti M, N, S, dan T, serta pada dataset video/frame berurutan sering terjadi *data leakage* jika pembagian datanya tidak hati-hati.  
> Dari sinilah pertanyaan inti proyek kami muncul: **pada perangkat biasa secara real-time, pendekatan mana yang lebih sesuai—ekstraksi *hand landmark* menggunakan MediaPipe Hands + MLP, atau klasifikasi citra langsung menggunakan MobileNetV3-Small?**

---

## Slide 3 — Tujuan dan Task Proyek
**Penyaji:** Gilbeth *(± 35 detik)*

> Task yang kami pilih adalah **Multi-Class Image Classification** pada citra RGB statis, di mana satu citra tangan dipetakan ke satu dari 29 kelas: 26 huruf alfabet ASL A sampai Z, ditambah 3 kelas kontrol yaitu `space`, `del`, dan `nothing` untuk kondisi tanpa tangan.  
> Tujuan kami ada empat: membangun sistem pengenalan dari citra dan webcam, membandingkan kedua model secara adil pada data yang identik, merangkai huruf hasil prediksi menjadi kata sederhana, serta mengevaluasi akurasi, efisiensi, dan keterbatasannya secara jujur.  
> Untuk penjelasan dataset dan strategi anti-leakage, selanjutnya akan disampaikan oleh Hilmy.

---

## Slide 4 — Dataset ASL Alphabet (Kaggle)
**Penyaji:** Hilmy *(± 35 detik)*

> Terima kasih Gilbeth.  
> Sumber data utama yang kami gunakan adalah dataset publik **ASL Alphabet** dari Kaggle, yang terdiri dari 87.000 citra RGB berukuran 200×200 piksel dalam 29 kelas seimbang—masing-masing 3.000 citra per kelas.  
> Dari total 87.000 citra tersebut, kami menggunakan **81.200 citra** yang dibagi secara stratified menjadi **55.100 data latih (63,3%)**, **13.050 data validasi (15%)**, dan **13.050 data uji (15%)**. Sementara **5.800 citra sisanya** sengaja dibuang sebagai penyangga antar-blok. Mengapa perlu penyangga? Saya jelaskan di slide berikutnya.

---

## Slide 5 — Split Anti-Leakage dan Pra-pemrosesan
**Penyaji:** Hilmy *(± 45 detik)*

> Sebelum melatih model, kami melakukan audit penuh terhadap 87.000 berkas menggunakan skrip verifikasi: hasilnya **0 berkas rusak** dan **0 duplikat byte-identik (MD5)**.  
> Namun analisis *perceptual hash* (dHash) menunjukkan bahwa frame yang nomornya bersebelahan hampir identik—median jarak dHash pada selisih nomor 1 hanya 1,0, dan baru mendatar di angka 20 sampai 23 pada selisih 50 hingga 100 citra. Jadi, jika dibagi secara acak, akurasi akan tampak terlalu optimistis akibat kebocoran data.  
> Karena itu kami menerapkan **pembagian berbasis blok berurutan** dengan **penyangga 100 citra** di setiap perbatasan blok, lalu menyimpannya ke satu berkas `split_manifest.csv` yang dibaca identik oleh kedua model.  
> Pra-pemrosesan dan augmentasi *on-the-fly* hanya diterapkan pada data latih sesuai jalur masing-masing: augmentasi piksel untuk MobileNetV3 dan augmentasi koordinat untuk MLP. Selanjutnya arsitektur kedua model akan dijelaskan oleh Dzaky.

---

## Slide 6 — Dua Pendekatan yang Dibandingkan
**Penyaji:** Dzaky *(± 40 detik)*

> Terima kasih Hilmy.  
> Di sini kita membandingkan dua representasi yang sangat berbeda pada data yang sama persis.  
> **Model utama** adalah **MediaPipe Hands + MLP**. MediaPipe mengekstraksi 21 titik landmark tangan 3D, dinormalisasi relatif terhadap pergelangan tangan menjadi vektor **63 fitur**, lalu diklasifikasikan oleh MLP ringan berukuran `63 → 128 → 64 → 28` ditambah aturan deteksi otomatis untuk kelas `nothing`. Total parameternya sangat kecil, hanya **18.652 parameter** dengan ukuran berkas **80,8 KB**. Karena hanya memakai geometri tangan, model ini diharapkan invarian terhadap warna latar.  
> **Model pembanding** adalah **MobileNetV3-Small** *pre-trained* ImageNet yang menerima citra RGB `224×224` secara langsung, dengan total **1.547.581 parameter** (sekitar **6,03 MB**). Pada webcam, model ini memakai kotak panduan ROI agar posisi tangan terfokus.

---

## Slide 7 — Strategi Pelatihan dan Alur Webcam
**Penyaji:** Dzaky & Aska *(± 45 detik)*

> **[Dzaky]:** Untuk strategi pelatihan, seluruh penyetelan hyperparameter hanya dilakukan pada data validasi. Pada **MLP**, hasil tuning terbaik memilih *learning rate* `3e-4`, *dropout* `0,2`, batch size 128, dengan *early stopping* dan diulang pada **3 seed** (42, 43, dan 44).  
> Sedangkan pada **MobileNetV3-Small**, kami menerapkan *fine-tuning* dua fase menggunakan GPU dengan *mixed precision* (AMP): Fase 1 melatih lapisan keluaran saja selama 5 epoch (`lr 1e-3`), lalu Fase 2 membuka seluruh jaringan (`lr 1e-4`) hingga berhenti otomatis oleh *early stopping* di epoch ke-8.  
> **[Aska]:** Untuk mengubah prediksi per frame di webcam menjadi kata yang stabil, kami membangun modul penstabil: suatu huruf hanya masuk ke teks bila prediksi yang sama bertahan selama `N` frame berturut-turut dengan confidence minimal `τ`. Kelas `nothing` berfungsi sebagai pemisah agar huruf kembar seperti L-L pada "HELLO" bisa diketik berurutan, sedangkan `space` dan `del` menjadi kontrol spasi dan hapus.

---

## Slide 8 — Alur Kerja Implementasi Sistem
**Penyaji:** Dzaky & Aska *(± 45 detik)*

> **[Dzaky]:** Slide ini merangkum seluruh alur kerja implementasi kami dari data mentah sampai aplikasi jadi dalam 5 tahap yang modular dan bisa direproduksi ulang:  
> Pertama, `prepare_dataset.py` mengaudit 87 ribu citra dan membangun `split_manifest.csv`.  
> Kedua, `extract_landmarks.py` menjalankan uji kelayakan MediaPipe dan menyimpan 63 fitur landmark ke cache `.npz` supaya training MLP jauh lebih cepat.  
> Ketiga, `train_mlp.py` dan `train_mobilenet.py` melatih kedua model pada GPU RTX 2050.  
> **[Aska]:** Keempat, `evaluate.py` menjalankan evaluasi terkunci untuk Skenario 1 sampai 6 beserta *block-bootstrap* dan benchmark kecepatan CPU.  
> Kelima, model terlatih diintegrasikan ke dua aplikasi siap pakai: `app_webcam.py` berbasis OpenCV desktop dan `app_web.py` berbasis FastAPI—termasuk dukungan kamera virtual seperti iVCam. Seluruh kode, manifest, dan model terlatih sudah tersedia di repositori GitHub kami. Selanjutnya, protokol evaluasi akan disampaikan oleh Lois.

---

## Slide 9 — Protokol dan 6 Skenario Evaluasi
**Penyaji:** Lois *(± 35 detik)*

> Terima kasih Dzaky dan Aska.  
> Agar perbandingan benar-benar adil dan objektif, data uji hanya digunakan satu kali setelah konfigurasi model dikunci. Kami merancang 6 skenario evaluasi:  
> Skenario 1 mengevaluasi performa *end-to-end* pada seluruh data uji, di mana kegagalan deteksi MediaPipe pada citra huruf tetap dihitung salah.  
> Skenario 2 mengevaluasi kedua model hanya pada *subset* citra yang tangannya terdeteksi MediaPipe, agar mutu klasifikasi terpisah dari kegagalan deteksi.  
> Skenario 3 mengukur kecepatan inferensi di CPU (target real-time ≥15 FPS atau ≤67 ms) serta ukuran model.  
> Skenario 4 dan 5 untuk uji webcam dan penyusunan kata, sementara Skenario 6 menganalisis *confusion matrix* huruf mirip dan uji perbedaan menggunakan *paired block-bootstrap* 95% untuk Macro F1. Sebelum hasil uji akhir, Hilmy dan Dzaky akan menampilkan hasil kelayakan MediaPipe dan kurva pelatihan terlebih dahulu.

---

## Slide 10 — Hasil Uji Kelayakan MediaPipe & Pelatihan
**Penyaji:** Hilmy & Dzaky *(± 50 detik)*

> **[Hilmy]:** Pada uji kelayakan di 1.400 sampel latih, konfigurasi default `200px` dengan confidence `0,5` hanya mendeteksi 87,4% tangan (kegagalan 12,6%, melebihi batas 10%). Sesuai protokol proposal, kami memperbesar citra ke `400px` dan menurunkan ambang ke `0,2`, sehingga deteksi naik menjadi **90,5%** (kegagalan **9,5% ≤ 10%**).  
> Namun saat ekstraksi penuh dilakukan, muncul temuan menarik: tingkat deteksi turun dari **90,6%** di *train*, menjadi **77,0%** di *val*, dan **35,3%** di *test*. Setelah kami periksa citranya, ternyata blok akhir `2551–3000` pada dataset Kaggle direkam membelakangi jendela yang sangat terang (*extreme backlighting*), sehingga tangan tampak seperti siluet hitam pekat tanpa tekstur kulit.  
> **[Dzaky]:** Di sisi kanan dapat dilihat kurva *cross-entropy loss* selama pelatihan. MLP konvergen sangat mulus dan mencapai Val Macro F1 (Detected) **87,8% ± 0,6%** across 3 seed. Sementara pada MobileNetV3-Small, terlihat jelas manfaat *two-phase fine-tuning*: *validation loss* langsung turun drastis begitu *backbone* dibuka di Fase 2 pada epoch 6 sampai 8, mencapai Val Macro F1 **69,6%**. Hasil pengujian akhirnya akan dipaparkan oleh Lois.

---

## Slide 11 — Hasil Evaluasi Utama: Akurasi & Efisiensi
**Penyaji:** Lois *(± 55 detik)*

> Sekarang kita lihat hasil pada data uji yang terkunci. Hasilnya menunjukkan *trade-off* yang sangat jelas dan menarik di ketiga skenario:  
> Pada **Skenario 1 (Full Test, 13.050 citra)**, **MobileNetV3-Small unggul dengan akurasi 75,8% dan Macro F1 75,0%**, jauh di atas MediaPipe+MLP yang berada di Macro F1 **42,7%**. Penyebab utamanya adalah kegagalan deteksi MediaPipe sebesar **64,8%** pada blok siluet gelap tadi, sementara CNN masih mampu membaca kontur siluet tangan.  
> Namun begitu kita lihat **Skenario 2 (Detected Subset, 4.443 citra)**—ketika tangan benar-benar terdeteksi MediaPipe—hasilnya berbalik total! **MediaPipe+MLP melesat ke akurasi 90,7% dan Macro F1 84,4%**, mengungguli MobileNetV3-Small (**77,5% akurasi / 73,7% Macro F1**). Uji *block-bootstrap* 95% menghasilkan interval selisih `+2,1%` hingga `+13,9%` yang tidak mencakup nol, artinya keunggulan MLP ini **signifikan secara statistik**.  
> Pada **Skenario 3 (Efisiensi CPU batch=1)**, kedua model sama-sama super ringan dan jauh melampaui target 15 FPS: **MediaPipe+MLP berjalan di 22,7 ms (44,1 FPS)** dengan hanya 18,7 ribu parameter, dan **MobileNetV3-Small di 10,2 ms (98,2 FPS)**.

---

## Slide 12 — Analisis Kesalahan & Confusion Matrix
**Penyaji:** Lois *(± 45 detik)*

> Di slide ini kita membedah kesalahan klasifikasi melalui *normalized confusion matrix*.  
> Di sebelah kiri, diagonal *confusion matrix* **MediaPipe+MLP (Detected)** terlihat sangat tajam dan bersih (akurasi 90,7%). Kesalahan yang tersisa sebagian besar memang terjadi pada pasangan huruf yang secara anatomi sangat mirip, seperti `A` tertukar ke `M` (30,6%) karena sama-sama berbentuk kepalan, `R` ke `U` (18,7%), serta `H` ke `G` (14,6%).  
> Di tengah, pada **MobileNetV3-Small**, kesalahan terbesar muncul pada `K` ke `V` (62,2%), `M` ke `N` (54,7%), dan `T` ke `del` (29,1%) akibat posisi jari dan siluet yang serupa saat pencahayaan gelap.  
> Kami juga menguji 28 citra uji bawaan Kaggle sebagai cek kualitatif: MobileNetV3 benar **28/28 (100%)**, sedangkan MediaPipe+MLP benar **19/28 (67,9%)**—lagi-lagi sebagian karena tangan pada beberapa citra gelap tidak terdeteksi MediaPipe. Selanjutnya implementasi aplikasi akan dijelaskan oleh Aska.

---

## Slide 13 — Implementasi Aplikasi & Antarmuka Demo
**Penyaji:** Aska *(± 45 detik)*

> Terima kasih Lois.  
> Agar sistem ini benar-benar bisa langsung dipakai dan didemonstrasikan, kami membangun **dua pilihan antarmuka aplikasi** yang keduanya ringan dan siap dijalankan tanpa perlu melatih ulang:  
> Pertama, **Aplikasi Desktop OpenCV (`app_webcam.py`)**—paling responsif untuk webcam real-time. Di layar tampil kerangka 21 titik tangan, Top-3 probabilitas, bar progres stabilisasi `N` frame, dan teks kata yang sedang disusun. Cukup tekan tombol `M` untuk langsung berganti antara MediaPipe+MLP dan MobileNetV3 (yang otomatis memunculkan kotak hijau ROI), serta tombol `F` untuk orientasi tangan kiri/kanan.  
> Kedua, **Aplikasi Web Ringan FastAPI (`app_web.py`)** dengan 3 tab: Webcam Real-Time—yang juga sudah kami lengkapi mode **Kamera OpenCV/iVCam** (MJPEG stream 24 FPS) sehingga tetap lancar untuk kamera virtual HP—, tab **Uji Gambar Side-by-Side** untuk membandingkan prediksi kedua model pada foto unggahan, serta tab **Dashboard Evaluasi**.  
> Untuk menjalankan di laptop mana pun, cukup *clone* repositori GitHub kami, klik 2× `setup.bat`, lalu klik `run_webcam.bat` atau `run_web.bat`. Terakhir, kesimpulan akan disampaikan oleh Gilbeth.

---

## Slide 14 — Kesimpulan dan Keterbatasan
**Penyaji:** Gilbeth *(± 50 detik)*

> Terima kasih Aska.  
> Dari seluruh rangkaian eksperimen yang telah kami jalankan, ada tiga kesimpulan utama yang menjawab rumusan masalah kami:  
> Pertama, **dalam kondisi pencahayaan normal ketika tangan terdeteksi**, **MediaPipe Hands + MLP jelas lebih unggul**—akurasi mencapai **90,7% (Macro F1 84,4%)**, hanya memakai **18,7 ribu parameter**, dan jauh lebih nyaman di webcam karena tangan bebas bergerak tanpa harus masuk ke kotak ROI statis.  
> Kedua, **MobileNetV3-Small lebih tangguh pada kondisi *backlighting* berat** (Macro F1 **75,0% vs 42,7%** pada full test) sekaligus paling cepat di CPU (**98,2 FPS**), meskipun mensyaratkan penempatan tangan di dalam kotak ROI.  
> Ketiga, **kedua model sangat ringan dan memenuhi syarat waktu nyata** di CPU biasa (44 FPS dan 98 FPS, jauh di atas target 15 FPS) serta mampu menyusun huruf ASL menjadi kata sederhana.  
> Adapun keterbatasan sistem ini adalah sensitivitas MediaPipe terhadap *backlighting* ekstrem, pengenalan yang masih berbasis pose statis (sehingga huruf dinamis J dan Z hanya dikenali dari 1 pose), serta domain yang masih alfabet ASL. Ke depannya sistem dapat dikembangkan dengan augmentasi *backlighting*, model sekuensial seperti LSTM/GRU, dan adaptasi ke bahasa isyarat Indonesia (SIBI/BISINDO).

---

## Slide 15 — Pembagian Tugas Kelompok
**Penyaji:** Gilbeth *(± 20 detik)*

> Berikut pembagian peran masing-masing anggota kelompok kami: saya sendiri di manajemen proyek dan penulisan laporan, Hilmy di verifikasi dataset dan skema anti-leakage, Dzaky di pengembangan dan pelatihan kedua model, Aska di integrasi aplikasi webcam/web dan repositori GitHub, serta Lois di evaluasi metrik, *bootstrap*, dan analisis kesalahan.

---

## Slide 16 — Timeline Pengerjaan: 8 Minggu
**Penyaji:** Gilbeth *(± 20 detik)*

> Seluruh rangkaian proyek ini dikerjakan terstruktur dalam 8 minggu, mulai dari studi literatur dan persiapan dataset, verifikasi anti-leakage, pelatihan kedua model, evaluasi terkunci, integrasi aplikasi webcam dan web, hingga penyusunan laporan serta presentasi akhir hari ini.

---

## Slide 17 — Penutup (Terima Kasih)
**Penyaji:** Gilbeth *(± 15 detik)*

> Sekian presentasi dari kelompok kami. Seluruh kode sumber, model terlatih, hasil evaluasi, dan aplikasi demo dapat diakses pada tautan GitHub yang tertera di layar.  
> Terima kasih atas perhatian Ibu dosen dan teman-teman sekalian. Jika ada pertanyaan atau ingin melihat demo langsung sistemnya, kami persilakan.

---

## Bonus: Contekan Jawaban Tanya-Jawab (Q&A Dosen)

1. **Q: Kenapa akurasi End-to-End MediaPipe+MLP di Skenario 1 cuma 34,3%, padahal biasanya di internet bisa 99%?**  
   **A:** Ada dua alasan ilmiah. Pertama, banyak tutorial internet memakai *random split*, sehingga frame yang bersebelahan (`dHash = 1,0`) bocor ke data uji dan menghasilkan akurasi semu ~99%. Kami memakai *block split* anti-leakage dengan penyangga 100 citra. Kedua, blok akhir `2551–3000` di dataset Kaggle direkam membelakangi jendela terang (*backlighting* ekstrem) sehingga tangan jadi siluet hitam pekat dan MediaPipe gagal mendeteksi 64,8% citra uji (yang kami hitung sebagai kesalahan). Begitu tangan terdeteksi (Skenario 2), akurasi MediaPipe+MLP langsung **90,7%**, jauh mengungguli MobileNetV3-Small (**77,5%**).

2. **Q: Kenapa MobileNetV3-Small tidak dipotong tangannya pakai MediaPipe dulu supaya tidak butuh kotak ROI?**  
   **A:** Karena tujuan proyek kami adalah membandingkan dua paradigma secara murni (berbasis landmark vs berbasis citra langsung). Kalau MobileNetV3 memakai detektor MediaPipe, perbandingannya jadi tercampur dan kegagalan deteksi MediaPipe akan ikut membebani model pembanding.

3. **Q: Kenapa pakai ASL, bukan BISINDO atau SIBI?**  
   **A:** Karena keterbatasan waktu untuk pengumpulan dan anotasi data primer skala besar, kami memakai dataset publik ASL Alphabet (87.000 citra) agar eksperimen perbandingan dua arsitektur ini valid dan bisa direproduksi. Kami mencatat secara eksplisit bahwa ini studi awal alfabet ASL dan arsitektur yang sama (khususnya pipeline MediaPipe + MLP) sangat mudah dilatih ulang untuk BISINDO/SIBI.

4. **Q: Kenapa jumlah kelas keluaran MLP berubah dari 29 menjadi 28 + aturan `nothing`?**  
   **A:** Sesuai rencana di Bagian 6.1 proposal, pada data latih hanya ada 25 citra `nothing` yang terdeteksi keliru oleh MediaPipe (dibanding ~1.700 citra per kelas huruf). Jumlah 25 terlalu sedikit untuk dipelajari MLP secara stabil, sehingga kelas `nothing` ditangani penuh oleh aturan deteksi MediaPipe (tangan tidak terdeteksi → `nothing`), dan MLP fokus mengklasifikasikan 28 kelas pose tangan.
