# Video & Photo to ASCII — Professional Studio

Aplikasi Python profesional namun tetap simpel untuk mengubah **Video**, **Foto/Gambar (`.jpg`, `.png`, `.webp`)**, maupun **Live Webcam** menjadi **ASCII Art** berkualitas tinggi — lengkap dengan **Audio Asli Sinkron**, **5 Efek Distorsi Real-Time**, **AI Segmentasi Subjek/Latar**, **Ultra-HD Braille**, **Kalimat Kustom Bergerak**, **Export `.mp4`/`.gif`/`.png`/`.txt`**, serta **Pemutar Terminal TrueColor**.

## Fitur Utama

1. **Simple Dark UI + Live Preview (Video, Foto & Webcam) + Audio Asli Sinkron**
   - Satu tombol **Pilih Video / Foto...** mendukung video (`.mp4`, `.mkv`, `.avi`, `.mov`, `.webm`) maupun foto (`.jpg`, `.png`, `.webp`, `.bmp`), serta **Webcam Live**.
   - **Foto Hidup (*Animated Photo*)**: Foto statis bisa diubah jadi gambar ASCII tajam (`.png` / `.txt`) ATAU dibuat bergerak menjadi **`.gif` / `.mp4`** memakai **Kalimat Kustom Bergerak** maupun efek **Glitch / Wave / CRT**!
   - **Putar dengan Audio Asli**: Suara asli video ikut diputar secara sinkron di UI maupun Terminal, lengkap dengan tombol **🔊 Audio / 🔇 Bisu**, slider volume, dan sinkronisasi saat *seek/pause/loop*.
   - Mode **Split Preview** untuk membandingkan Video/Webcam Asli vs hasil ASCII secara berdampingan.
2. **5 Efek Distorsi Real-Time (Preview, Webcam, Terminal & Export)**
   - **Glitch Cyberpunk**: Sobekan blok scanline horizontal, *RGB chromatic split*, dan korupsi karakter ASCII digital.
   - **Gelombang (Wave)**: Riak distorsi gelombang cair sinusoidal animasi.
   - **CRT / VHS Retro**: Lengkung tabung layar monitor tua, garis *scanlines*, dan *tracking bar* VHS.
   - **Fisheye (Cembung)** & **Pusaran (Spiral)**: Distorsi lensa cembung & pusaran artistik (dengan slider **Intensitas Distorsi `10%–100%`**).
2. **Export Video `.mp4` (H.264 + Audio) & Animasi `.gif`**
   - Render satu-jalan (*single-pass*) langsung melalui FFmpeg (`libx264` + `yuv420p` + `+faststart`) sehingga kompatibel di Windows Media Player, WhatsApp, Browser, dan media sosial.
   - Mempertahankan **audio asli video** pada format `.mp4`, atau membuat `.gif` tajam dengan palet adaptif (`palettegen/paletteuse`).
   - Dilengkapi dialog progres, estimasi sisa waktu (ETA), dan tombol batalkan.
3. **AI Efek Latar (`selfie_segmenter.tflite` + MediaPipe)**
   - **Normal (Penuh)**: Seluruh frame diubah menjadi ASCII.
   - **Fokus Subjek (Hapus BG)**: Latar belakang dibersihkan otomatis sehingga hanya orang/subjek utama yang tampil tajam dalam ASCII.
   - **Hybrid (BG ASCII)**: Subjek utama tetap tajam seperti video asli sementara seluruh latar belakang berubah menjadi ASCII *real-time* (sangat cocok dipadukan dengan *Matrix Hijau* atau *Retro Amber*).
4. **Kualitas Visual Ultra-Detail (Hingga 360 Kolom + Braille 2×4 + Kalimat Kustom)**
   - **Slider Resolusi Tinggi (`60–360 kol`)**: Mendukung hingga ~40.000 karakter per frame dengan *dual-tier font scaling* otomatis.
   - **Ultra-HD Braille (`2×4` sub-piksel)**: Memadatkan **8× lebih banyak piksel** per sel karakter menggunakan *Bayer 4×4 ordered dithering* sehingga detail wajah, garis tipis, dan gradasi hampir setajam video asli.
   - **Mode Kalimat Kustom (Teks Bergerak)**: Isi video langsung dengan **kalimat/kata pilihanmu sendiri** (font *Consolas Bold* + modulasi cahaya 256-level & *ambient glow* tipis) dengan 5 pilihan gerakan: `Jalan Kiri (←)`, `Jalan Kanan (→)`, `Hujan Matrix (↓)`, `Diagonal (↘)`, atau `Diam`.
   - **Auto-HD + Perceptual Density LUT**: Kalibrasi kepadatan piksel nyata pada font `Consolas`, *CLAHE local contrast*, *unsharp mask*, dan *chromatic normalization*.
   - 4 Mode Warna (`Warna Asli RGB`, `Putih Klasik`, `Matrix Hijau`, `Retro Amber`) & 6 Gaya Karakter (`Halus`, `Ultra-HD Braille`, `Kalimat Kustom`, `Blok ░▒▓█`, `Standar`, `Minimalis`).
5. **Mode Terminal Bebas Flicker/Ghosting**
   - Sinkronisasi waktu real-time (`perf_counter`), auto-fit ukuran terminal, dan kontrol keyboard (`Spasi`, `C`, `S`, `I`, `+/-`, `Q`).

## Instalasi

```bash
pip install -r requirements.txt
```

## Cara Menjalankan

### 1. Buka UI Studio (Video, Webcam AI & Export)

```bash
python video_to_ascii.py
```

Atau langsung membuka file video tertentu:

```bash
python video_to_ascii.py contoh_video.mp4
```

### 2. Export Langsung via Terminal (Headless CLI)

```bash
# Export ke MP4 Ultra-HD Braille (resolusi 2x4 sub-piksel)
python video_to_ascii.py contoh_video.mp4 --export hasil_braille.mp4 --style braille --width 240 --color rgb

# Export foto ke PNG resolusi tinggi (Ultra-HD Braille) atau teks ASCII (.txt)
python video_to_ascii.py foto.jpg --export foto_ascii.png --style braille --width 240 --color rgb
python video_to_ascii.py foto.jpg --export foto_ascii.txt --style detail --width 160

# Export foto menjadi GIF animasi dengan Kalimat Kustom Hujan Matrix!
python video_to_ascii.py foto.jpg --export foto_matrix.gif --style kalimat --text "HELLO WORLD - " --text-motion rain_down --color matrix

# Export ke MP4 dengan efek Glitch Cyberpunk + Ultra-HD Braille + audio asli
python video_to_ascii.py contoh_video.mp4 --export hasil_glitch.mp4 --style braille --width 220 --distortion glitch --dist-strength 0.7

# Export ke MP4 berisi Kalimat Kustom pilihanmu sendiri
python video_to_ascii.py contoh_video.mp4 --export hasil_kalimat.mp4 --style kalimat --width 200 --text "BELAJAR PYTHON SERU - "

# Export ke MP4 (H.264 + audio asli) dengan efek Hybrid Matrix
python video_to_ascii.py contoh_video.mp4 --export hasil_matrix.mp4 --color matrix --bg hybrid_bg

# Export ke GIF animasi dengan tampilan Split View
python video_to_ascii.py contoh_video.mp4 --export preview.gif --split
```

### 3. Putar Langsung di Terminal

```bash
python video_to_ascii.py contoh_video.mp4 --terminal --color rgb --style detail
```

## Struktur Proyek

- `video_to_ascii.py` — Aplikasi utama (UI Studio, Webcam Live, kontrol Audio, Efek Distorsi, dialog Export, dan CLI).
- `ascii_engine.py` — Mesin konversi ASCII/Braille/Kalimat, `DistortionEngine`, AI `SubjectSegmenter`, Glyph Atlas renderer, dan pemutar terminal.
- `audio_player.py` — Pemutar audio asli video berbasis FFmpeg + `sounddevice` dengan sinkronisasi *seek/pause/loop*.
- `exporter.py` — Pipeline ekspor `.mp4` (H.264 + audio muxing), `.gif` adaptif, dan perekam webcam real-time.
- `selfie_segmenter.tflite` — Model AI TFLite lokal untuk segmentasi subjek/latar belakang.
- `requirements.txt` — Daftar dependensi Python.
