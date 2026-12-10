---
description: Kebiasaan kerja GitHub & alur push untuk proyek ASCII-Art-Converter
---

# Kebiasaan Kerja GitHub

1. **Utamakan MCP GitHub untuk Push**:
   - Saat melakukan push perubahan ke repository GitHub (`edwardsajaaa/ASCII-Art-Converter`), utamakan menggunakan tool **MCP `github` (`push_files` / `create_or_update_file`)** daripada `git push` di terminal agar tidak memicu popup *GitHub Select Account*.
   - Setelah push berhasil melalui MCP, jalankan `git fetch origin` / `git pull --ff-only` di lokal (jika tidak ada perubahan lokal belum tersinkron) atau sesuaikan `git reset --soft` bila perlu agar riwayat branch lokal tetap rapi dan sinkron dengan `origin/main`.
2. **Commit & Push Setiap Fitur Kecil**:
   - Utamakan untuk segera melakukan commit/push setiap kali menyelesaikan satu fitur kecil, perbaikan bug, atau optimasi yang sudah diverifikasi, daripada menumpuk banyak perubahan dalam satu push besar.
   - Gunakan pesan commit yang jelas dan ringkas sesuai perubahan yang baru diselesaikan.
3. **Jaga Kebersihan Repository**:
   - Jangan pernah mem-push folder `.venv/`, `__pycache__/`, atau file media hasil uji sementara (`*.mp4`, `*.gif` pengujian).
