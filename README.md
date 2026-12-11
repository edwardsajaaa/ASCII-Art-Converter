# Video & Photo to ASCII - Professional Studio

Aplikasi Python lintas platform (**Windows & macOS**) yang ringan, efisien RAM, namun tetap simpel untuk mengubah **Video**, **Foto/Gambar (`.jpg`, `.png`, `.webp`)**, maupun **Live Webcam** menjadi **ASCII Art** berkualitas tinggi, lengkap dengan **Audio Asli Sinkron**, **Mode Reaktif Audio (Beat)**, **Sketsa Tepi (Edge-Aware)**, **Kamera Virtual (Zoom/Meet/OBS)**, **5 Efek Distorsi Real-Time**, **AI Segmentasi Subjek/Latar**, **Ultra-HD Braille (2×4)**, **Kalimat Kustom Bergerak**, **Export `.mp4`/`.gif`/`.png`/`.txt`**, serta **Pemutar Terminal TrueColor**.

---

## Daftar Isi

1. [Fitur Utama](#fitur-utama)
2. [Persyaratan Sistem](#persyaratan-sistem)
3. [Panduan Instalasi (Windows)](#panduan-instalasi-windows)
4. [Panduan Instalasi (macOS)](#panduan-instalasi-macos)
5. [Panduan Menggunakan UI Studio (Langkah demi Langkah)](#panduan-menggunakan-ui-studio-langkah-demi-langkah)
6. [Panduan Mode Terminal & CLI](#panduan-mode-terminal--cli)
7. [Struktur Proyek](#struktur-proyek)
8. [Pemecahan Masalah (Troubleshooting)](#pemecahan-masalah-troubleshooting)

---

## Fitur Utama

1. **Simple Dark UI + Live Preview (Video, Foto & Webcam)**
   - Satu tombol **Pilih Video / Foto...** mendukung format video (`.mp4`, `.mkv`, `.avi`, `.mov`, `.webm`, `.wmv`, `.m4v`) dan foto (`.jpg`, `.jpeg`, `.png`, `.webp`, `.bmp`, `.tiff`).
   - Mode **Webcam Live** (cermin *real-time*) dengan tombol rekam langsung ke **`.mp4`** serta tombol **Virtual Cam** untuk mengirim output ASCII (1280×720) langsung ke **Zoom, Google Meet, Discord, atau OBS Studio** via `pyvirtualcam`.
   - **Split Preview** untuk membandingkan Video/Foto/Webcam Asli vs hasil ASCII secara berdampingan.
   - **Foto Hidup (*Animated Photo*)**: foto statis dapat dibuat bergerak secara *live* maupun diekspor jadi `.gif`/`.mp4` menggunakan **Kalimat Kustom Bergerak** atau **Efek Distorsi**.
2. **Audio Asli Video Sinkron (Hemat RAM ~1 MB Konstan)**
   - Suara asli video diputar sinkron (*audio as master clock*) menggunakan *streaming* FFmpeg + `sounddevice`, sehingga RAM tetap stabil berapa pun durasi video.
   - Dilengkapi tombol **🔊 Audio / 🔇 Bisu**, slider **Volume**, sinkronisasi otomatis saat *Pause*, *Seek*, dan *Loop*, serta opsi **Reaktif Audio (Beat)** agar kecerahan, kontras, intensitas distorsi, dan kecepatan kalimat berdenyut mengikuti energi musik (dari audio video maupun mikrofon *live* di Webcam/Foto/Demo, termasuk saat export `.mp4`/`.gif`).
3. **Kualitas Visual Ultra-Detail (Hingga 360 Kolom + Braille 2×4 + Kalimat Bergerak)**
   - **Slider Detail / Lebar (`60–360 kol`)** dengan *dual-tier font scaling* otomatis.
   - **Ultra-HD Braille (`2×4` sub-piksel)**: memberi **8× lebih banyak titik piksel** per sel dengan *Bayer 4×4 dithering*.
   - **Kalimat Kustom Bergerak**: isi gambar/video dengan kalimat pilihanmu sendiri (*Consolas/Menlo Bold* + gradasi cahaya 256-level) dengan 6 animasi: `Jalan Kiri (←)`, `Jalan Kanan (→)`, `Hujan Matrix (↓)`, `Naik-Turun (↑↓)`, `Diagonal (↘)`, dan `Diam`.
   - **Auto-HD + Perceptual Density LUT**: kalibrasi kepadatan piksel nyata pada font monospace, *CLAHE local contrast*, dan penajaman tepi.
   - **Sketsa Tepi (*Edge-Aware ASCII*)**: mendeteksi arah kontur objek dengan gradien Sobel terkoreksi rasio aspek sel untuk menggambar garis tepi `|`, `/`, `-`, `\` layaknya sketsa tangan.
   - 7 Mode Warna dengan **Gradasi Halus 256-Level & Bilinear Shading**: `Warna Asli RGB` (tone-curve sinematik), `Putih Klasik`, `Matrix Hijau`, `Retro Amber`, `Gradasi Cyberpunk`, `Gradasi Sunset`, dan `Gradasi Aurora`, serta 7 Gaya Karakter (`Halus`, `Sketsa Tepi (Edge)`, `Ultra-HD Braille`, `Kalimat Kustom`, `Blok ░▒▓█`, `Standar`, `Minimalis`).
4. **5 Efek Distorsi Real-Time**
   - `Glitch Cyberpunk` (sobekan scanline + *RGB split* + korupsi karakter), `Gelombang (Wave)`, `CRT / VHS Retro`, `Fisheye (Cembung)`, dan `Pusaran (Spiral)` lengkap dengan slider **Intensitas Distorsi (`10%–100%`)**.
5. **AI Efek Latar (`selfie_segmenter.tflite` + MediaPipe)**
   - **Normal (Penuh)**: seluruh frame menjadi ASCII.
   - **Fokus Subjek (Hapus BG)**: latar belakang dibersihkan sehingga hanya orang/subjek utama yang tampil sebagai ASCII.
   - **Hybrid (BG ASCII)**: subjek tetap tajam seperti video asli sementara latar belakang berubah menjadi ASCII *real-time*.
6. **Export Profesional (`.mp4`, `.gif`, `.png`, `.txt`) & Pemutar Terminal**
   - Export `.mp4` memakai `libx264` (`yuv420p` + `+faststart` + audio AAC 192 kbps) agar kompatibel di Windows Media Player, QuickTime, WhatsApp, Instagram, dan browser.
   - Export `.gif` memakai palet adaptif (`palettegen/paletteuse`) yang tajam dan ringan.

---

## Persyaratan Sistem

- **Sistem Operasi**: Windows 10/11 (64-bit) atau macOS 12+ (Intel maupun Apple Silicon M1/M2/M3/M4).
- **Python**: Versi **3.9 – 3.13** (disarankan **Python 3.11 atau 3.12** untuk kompatibilitas terbaik MediaPipe & OpenCV).
- **FFmpeg**: **Tidak perlu install manual** (sudah otomatis dibundel oleh paket `imageio-ffmpeg`).
- **File Model AI**: Pastikan file `selfie_segmenter.tflite` tetap berada di dalam folder utama proyek agar fitur **Efek Latar (AI)** dapat berjalan.

---

## Panduan Instalasi (Windows)

Ikuti langkah berikut dari awal sampai aplikasi berjalan di **Windows 10/11**:

### Langkah 1: Instal Python & Git
1. Unduh dan instal Python dari https://www.python.org/downloads/windows/.
   - **PENTING**: Saat layar instalasi muncul, wajib centang opsi **"Add python.exe to PATH"** sebelum menekan *Install Now*.
2. (Opsional jika ingin *clone* lewat terminal) Unduh dan instal Git dari https://git-scm.com/download/win.
3. Buka **PowerShell** atau **Windows Terminal**, lalu pastikan Python sudah terbaca:
   ```powershell
   python --version
   ```

### Langkah 2: Unduh / Clone Repository
```powershell
git clone https://github.com/edwardsajaaa/ASCII-Art-Converter.git
cd ASCII-Art-Converter
```
*(Alternatif tanpa Git: klik tombol **Code → Download ZIP** di GitHub, ekstrak foldernya, lalu buka PowerShell di dalam folder hasil ekstrak tersebut).*

### Langkah 3: Buat & Aktifkan Virtual Environment (`.venv`)
```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```
> **Catatan PowerShell**: Jika muncul pesan error *"running scripts is disabled on this system"*, jalankan perintah ini terlebih dahulu lalu ulangi aktivasi:
> ```powershell
> Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
> .\.venv\Scripts\Activate.ps1
> ```
> Jika berhasil, awalan terminal akan berubah menjadi `(.venv) PS ...>`.

### Langkah 4: Instal Semua Dependensi
```powershell
python -m pip install --upgrade pip
pip install -r requirements.txt
```

### Langkah 5: Jalankan Program
```powershell
python video_to_ascii.py
```
Jendela **Video to ASCII - Professional Studio** akan langsung terbuka dengan animasi **Mode Demo Live**.

*(Untuk menutup virtual environment setelah selesai memakai program, ketik `deactivate`).*

---

## Panduan Instalasi (macOS)

Ikuti langkah berikut dari awal sampai aplikasi berjalan di **macOS (Intel & Apple Silicon M1/M2/M3/M4)**:

### Langkah 1: Siapkan Homebrew, Python, Tkinter & PortAudio
Buka aplikasi **Terminal** (tekan `Cmd + Space`, ketik `Terminal`, lalu tekan `Enter`).

1. Jika belum memiliki **Homebrew**, instal terlebih dahulu:
   ```bash
   /bin/bash -c "$(curl -fsSL https://raw.githubusercontent.com/Homebrew/install/HEAD/install.sh)"
   ```
   *(Di macOS Apple Silicon, ikuti instruksi `eval "$(/opt/homebrew/bin/brew shellenv)"` yang muncul di akhir instalasi Homebrew).*
2. Instal **Python 3**, **python-tk** (wajib untuk antarmuka UI `tkinter`), dan **portaudio** (wajib untuk pemutaran audio `sounddevice`):
   ```bash
   brew install python@3.12 python-tk@3.12 portaudio git
   ```
3. Pastikan Python sudah terpasang:
   ```bash
   python3.12 --version
   ```
   *(Jika kamu memakai Python 3.11 atau 3.13 dari Homebrew, cukup sesuaikan angkanya, misalnya `python-tk@3.11` dan `python3.11`).*

### Langkah 2: Clone Repository
```bash
git clone https://github.com/edwardsajaaa/ASCII-Art-Converter.git
cd ASCII-Art-Converter
```

### Langkah 3: Buat & Aktifkan Virtual Environment (`.venv`)
```bash
python3.12 -m venv .venv
source .venv/bin/activate
```
Jika berhasil, awalan Terminal akan berubah menjadi `(.venv) ... $`.

### Langkah 4: Instal Semua Dependensi
```bash
pip install --upgrade pip
pip install -r requirements.txt
```

### Langkah 5: Berikan Izin Kamera (Khusus Fitur Webcam Live)
Jika kamu ingin memakai tombol **Webcam Live** di macOS:
1. Buka **System Settings** → **Privacy & Security** → **Camera**.
2. Aktifkan izin untuk aplikasi yang kamu pakai menjalankan program (**Terminal**, **iTerm2**, atau **Visual Studio Code**).
3. Restart Terminal jika baru saja memberikan izin.

### Langkah 6: Jalankan Program
```bash
python video_to_ascii.py
```
Jendela **Video to ASCII - Professional Studio** akan langsung terbuka.

*(Setelah selesai menggunakan aplikasi, tutup jendela lalu ketik `deactivate` di Terminal untuk keluar dari virtual environment).*

---

## Panduan Menggunakan UI Studio (Langkah demi Langkah)

### 1. Memilih Sumber Media
- **Buka Video atau Foto**: Klik tombol biru **`Pilih Video/Foto`** di pojok kanan atas, lalu pilih file `.mp4/.mkv/.mov` atau foto `.jpg/.png/.webp`.
- **Mode Webcam Live**: Klik tombol **`Webcam`** untuk menampilkan kamera secara *real-time*. Klik **`■ Stop Cam`** untuk kembali ke mode demo.
- **Kamera Virtual (Zoom / Google Meet / Discord / OBS)**: Klik tombol **`Virtual Cam`** untuk memancarkan hasil ASCII saat ini (1280×720) sebagai perangkat kamera virtual (mis. *OBS Virtual Camera*). Klik **`● Stop VCam`** untuk berhenti.
- **Mode Demo Live**: Saat pertama kali dibuka tanpa memilih file, aplikasi otomatis menampilkan animasi demo agar kamu bisa langsung mencoba semua pengaturan.

### 2. Mengatur Pemutaran & Audio
- **`⏸ Jeda` / `▶ Putar`**: Menjeda atau melanjutkan pemutaran video, animasi foto, serta audio secara sinkron.
- **`🔊 Audio` / `🔇 Bisu`** + **Slider Volume**: Mematikan/menyalakan suara asli video dan mengatur volume pemutaran.
- **Timeline Slider**: Geser langsung ke detik mana pun pada video (audio otomatis mengikuti posisi detik yang dipilih).

### 3. Mengatur Kualitas & Efek Visual (Panel Bawah)
- **`Detail / Lebar` (`60–360 kol`)**: Makin besar angkanya, makin rapat karakter dan makin tajam detail gambar.
- **`Kontras` (`0.50x–2.40x`)**: Menyesuaikan ketajaman terang/gelap video.
- **`Mode Warna`**: Pilih antara `Warna Asli (RGB)`, `Putih Klasik`, `Matrix Hijau`, `Retro Amber`, `Gradasi Cyberpunk`, `Gradasi Sunset`, atau `Gradasi Aurora` (seluruhnya memakai gradasi 256-level & interpolasi warna halus).
- **`Gaya Karakter`**:
  - `Halus (Detail Tinggi)`: 95 karakter terkalibrasi, cocok untuk umum.
  - `Sketsa Tepi (Edge)`: menggambar kontur wajah/objek dengan karakter arah `|`, `/`, `-`, `\` berdasarkan gradien Sobel.
  - `Ultra-HD Braille (2x4)`: detail ekstra tajam (8× sub-piksel).
  - `Kalimat Kustom (Teks)`: otomatis memunculkan kolom **`Isi Kalimat`** dan dropdown **`Gerakan`** (`Jalan Kiri`, `Jalan Kanan`, `Hujan Matrix`, `Naik-Turun`, `Diagonal`, `Diam`). Ketik teks bebas dan lihat hasilnya langsung berubah *live*!
  - `Blok Modern (░▒▓█)`, `Standar Klasik`, `Minimalis`.
- **`Efek Latar (AI)`**:
  - `Normal (Penuh)`: seluruh layar menjadi ASCII.
  - `Fokus Subjek (Hapus BG)`: hanya orang/subjek yang tampil dalam ASCII.
  - `Hybrid (BG ASCII)`: orang tetap video asli, latar belakang berubah menjadi ASCII.
  *(Saat pertama kali dipilih, model AI `selfie_segmenter.tflite` dimuat otomatis di latar belakang ~2–3 detik, lalu langsung aktif).*
- **`Efek Distorsi`**: Pilih `Glitch Cyberpunk`, `Gelombang (Wave)`, `CRT / VHS Retro`, `Fisheye (Cembung)`, atau `Pusaran (Spiral)`. Saat aktif, slider **`Intensitas Distorsi` (`10%–100%`)** akan muncul otomatis.
- **4 Opsi Cepat (Baris Paling Bawah)**:
  - `Auto-HD (Tajamkan Detail)`: aktifkan *CLAHE* & penajaman kontur.
  - `Split Preview (Asli vs ASCII)`: tampilkan perbandingan berdampingan atau hilangkan centang untuk tampilan ASCII penuh.
  - `Invert Terang/Gelap`: balik intensitas cahaya.
  - `Reaktif Audio (Beat)`: gerakkan kecerahan, distorsi, dan kecepatan kalimat mengikuti beat musik (otomatis dari audio video, atau mikrofon *live* pada mode Webcam/Foto/Demo).

### 4. Menyimpan & Mengekspor Hasil
- **Simpan 1 Frame (Snapshot)**: Klik **`Simpan`** untuk menyimpan frame saat ini sebagai gambar **`.png`** atau teks murni **`.txt`**.
- **Export Video (`.mp4` / `.gif`)**:
  1. Klik tombol **`Export`** (saat video dimuat).
  2. Pilih format: **`MP4 Video (H.264 + Audio)`** atau **`GIF Animasi (15 FPS Web-Ready)`**.
  3. Centang opsi audio asli dan/atau *Split View* bila diinginkan.
  4. Klik **`Pilih Lokasi & Export...`**, pantau progres + estimasi waktu (ETA), atau klik **`Batalkan`** kapan saja.
- **Export Foto (`.png` / `.txt` / Animasi 4 Detik `.gif` & `.mp4`)**:
  - Saat foto dimuat, klik **`Export Foto`**. Kamu bisa menyimpan gambar statis `.png`/`.txt`, atau merender foto menjadi **animasi 4 detik `.gif`/`.mp4`** jika memakai Kalimat Bergerak atau Distorsi!
- **Rekam Webcam Live**: Saat Webcam aktif, klik **`● Rekam MP4`**, pilih lokasi simpan, lalu klik **`■ Stop Rekam`** jika sudah selesai.
- **Putar di Terminal**: Klik tombol **`Terminal`** untuk memutar video/foto yang sedang dimuat langsung di jendela terminal dengan seluruh preset yang sedang aktif.

---

## Panduan Mode Terminal & CLI

Selain lewat UI, program dapat dijalankan langsung lewat **PowerShell (Windows)** maupun **Terminal (macOS)**, baik untuk memutar langsung di terminal maupun *headless export* tanpa membuka jendela UI.

*(Pastikan `.venv` sudah aktif sebelum menjalankan perintah di bawah).*

### 1. Membuka File Langsung di UI
```bash
python video_to_ascii.py contoh_video.mp4
python video_to_ascii.py foto_saya.jpg
```

### 2. Memutar Langsung di Terminal (`--terminal`)
```bash
# Putar video di terminal dengan warna RGB & audio asli sinkron
python video_to_ascii.py contoh_video.mp4 --terminal --color rgb --style detail

# Putar di terminal dengan mode Ultra-HD Braille + Glitch Cyberpunk
python video_to_ascii.py contoh_video.mp4 --terminal --style braille --distortion glitch

# Putar di terminal tanpa suara
python video_to_ascii.py contoh_video.mp4 --terminal --no-audio

# Tampilkan foto di terminal
python video_to_ascii.py foto_saya.jpg --terminal --style braille --color rgb
```

**Kontrol Keyboard Saat Mode Terminal (Windows & macOS):**
- `Spasi` : Jeda / Lanjutkan (*Pause / Play*)
- `M` : Mute / Unmute Audio
- `R` : Nyalakan / Matikan Reaktif Audio (Beat)
- `D` : Ganti Efek Distorsi
- `C` : Ganti Mode Warna
- `S` : Ganti Gaya Karakter
- `E` : Nyalakan / Matikan Auto-HD
- `I` : *Invert* Terang/Gelap
- `+` / `-` : Tambah / kurangi kontras
- `Q`, `Esc`, atau `Ctrl + C` : Keluar bersih.

### 3. Export Langsung Tanpa UI (`--export`)
```bash
# Export video ke MP4 (H.264 + audio asli) mode Ultra-HD Braille 240 kolom
python video_to_ascii.py contoh_video.mp4 --export hasil_braille.mp4 --style braille --width 240 --color rgb

# Export video dengan efek Glitch Cyberpunk + audio asli
python video_to_ascii.py contoh_video.mp4 --export hasil_glitch.mp4 --style braille --width 220 --distortion glitch --dist-strength 0.7

# Export video dengan Kalimat Kustom bergerak (Hujan Matrix)
python video_to_ascii.py contoh_video.mp4 --export hasil_kalimat.mp4 --style kalimat --width 200 --text "BELAJAR PYTHON SERU - " --text-motion rain_down --color matrix

# Export video dengan AI Hybrid (subjek asli + latar Matrix ASCII)
python video_to_ascii.py contoh_video.mp4 --export hasil_hybrid.mp4 --color matrix --bg hybrid_bg

# Export video ke GIF Split View (Asli vs ASCII)
python video_to_ascii.py contoh_video.mp4 --export preview.gif --split

# Export foto ke PNG resolusi tinggi atau teks murni (.txt)
python video_to_ascii.py foto_saya.jpg --export foto_ascii.png --style braille --width 240 --color rgb
python video_to_ascii.py foto_saya.jpg --export foto_ascii.txt --style detail --width 160

# Export foto statis menjadi GIF animasi Kalimat Hujan Matrix (4 detik)
python video_to_ascii.py foto_saya.jpg --export foto_matrix.gif --style kalimat --text "HELLO WORLD - " --text-motion rain_down --color matrix
```

### Daftar Lengkap Opsi CLI

| Opsi | Nilai yang Didukung | Default | Keterangan |
| :--- | :--- | :--- | :--- |
| `--terminal`, `-t` | *(flag)* | `False` | Putar video/tampilkan foto langsung di terminal |
| `--export`, `-o` | `<path>` (`.mp4`/`.gif`/`.png`/`.txt`) | `None` | Export langsung tanpa membuka UI |
| `--split` | *(flag)* | `False` | Sertakan perbandingan Asli vs ASCII saat `--export` |
| `--no-audio` | *(flag)* | `False` | Matikan suara saat `--terminal` atau `--export .mp4` |
| `--width`, `-w` | `60` – `360` | `180` | Lebar kolom karakter |
| `--color` | `rgb`, `mono`, `matrix`, `amber`, `cyberpunk`, `sunset`, `ocean` | `rgb` | Skema warna & gradasi output |
| `--style` | `detail`, `edge`, `braille`, `kalimat`, `blok`, `standar`, `minimal` | `detail` | Gaya karakter ASCII |
| `--text` | `"teks bebas"` | `"ASCII STUDIO - ..."` | Isi kalimat untuk `--style kalimat` |
| `--text-motion` | `scroll_left`, `scroll_right`, `rain_down`, `up_down`, `diagonal`, `static` | `scroll_left` | Arah gerakan teks pada mode `kalimat` |
| `--bg` | `normal`, `subject_only`, `hybrid_bg` | `normal` | Mode segmentasi AI (`selfie_segmenter.tflite`) |
| `--distortion` | `none`, `glitch`, `wave`, `crt`, `fisheye`, `swirl` | `none` | Efek distorsi visual |
| `--dist-strength` | `0.1` – `1.0` | `0.55` | Kekuatan efek distorsi |
| `--contrast` | `0.5` – `2.4` | `1.15` | Tingkat kontras |
| `--no-enhance` | *(flag)* | `False` | Matikan Auto-HD (CLAHE + sharpening) |
| `--invert` | *(flag)* | `False` | Balik terang/gelap |
| `--audio-reactive` | *(flag)* | `False` | Aktifkan denyut visual ASCII mengikuti energi/beat audio |
| `--speed` | angka desimal (mis. `1.0`, `1.5`) | `1.0` | Kecepatan putar di mode `--terminal` |

---

## Struktur Proyek

- `video_to_ascii.py`: Aplikasi utama (UI Studio, Webcam Live, kontrol Audio, Efek Distorsi, dialog Export, dan CLI).
- `ascii_engine.py`: Mesin konversi ASCII/Braille/Kalimat, `DistortionEngine`, AI `SubjectSegmenter`, Glyph Atlas renderer, dan pemutar terminal.
- `audio_player.py`: Pemutar audio streaming FFmpeg + `sounddevice` (master clock bebas putus, RAM konstan ~1 MB).
- `exporter.py`: Pipeline ekspor FFmpeg terpadu untuk `.mp4` (H.264 + audio), `.gif`, `.png`, `.txt`, dan perekam webcam.
- `selfie_segmenter.tflite`: Model AI TFLite lokal untuk segmentasi subjek/latar belakang.
- `requirements.txt`: Daftar pustaka Python yang diperlukan.

---

## Pemecahan Masalah (Troubleshooting)

| Masalah | OS | Solusi |
| :--- | :--- | :--- |
| `Activate.ps1 cannot be loaded because running scripts is disabled` | Windows | Jalankan `Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass` di PowerShell, lalu aktifkan ulang `.\.venv\Scripts\Activate.ps1`. |
| `ModuleNotFoundError: No module named '_tkinter'` | macOS | Instal `brew install python-tk@3.12` (sesuai versi Python yang dipakai) lalu buat ulang `.venv`. |
| `OSError: PortAudio library not found` saat memutar suara | macOS | Instal pustaka PortAudio lewat Homebrew: `brew install portaudio`, lalu jalankan ulang aplikasi. |
| Webcam gagal dibuka / layar hitam | macOS | Buka **System Settings → Privacy & Security → Camera**, izinkan aplikasi Terminal / VS Code, lalu restart Terminal. |
| Webcam gagal dibuka | Windows | Pastikan kamera tidak sedang dipakai Zoom/Meet/Discord/OBS dan aktifkan izin kamera di *Settings → Privacy & security → Camera*. |
| Mode `Efek Latar (AI)` menampilkan peringatan model tidak ditemukan | Semua | Pastikan file `selfie_segmenter.tflite` ada di folder yang sama dengan `video_to_ascii.py`, dan `mediapipe` sudah terpasang (`pip install mediapipe`). |
| Karakter `░▒▓█` atau Braille tampak kotak di Terminal | Windows | Gunakan **Windows Terminal** (bukan Command Prompt lawas) dengan font **Consolas** atau **Cascadia Mono**. |
| Tombol `Virtual Cam` gagal membuka perangkat | Windows / macOS | Pastikan **OBS Studio** (OBS Virtual Camera) sudah terpasang. Di macOS, jalankan OBS Virtual Camera minimal sekali agar ekstensi kamera terdaftar. |
