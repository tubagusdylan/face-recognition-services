# Panduan Menjalankan Face Recognition Service

Dokumentasi step-by-step untuk menjalankan proyek ini di **local** dan di **VPS**.

| Lingkungan | Path / Port |
| :--- | :--- |
| Local | folder clone proyek, port `9000` |
| VPS | `/var/www/absen/face-recognition-services`, port `8000` (atau di balik Nginx) |

---

## Daftar Isi

1. [Prasyarat](#1-prasyarat)
2. [Setup Local](#2-setup-local)
3. [Setup VPS (Native + PM2)](#3-setup-vps-native--pm2)
4. [Setup VPS (Docker — opsional)](#4-setup-vps-docker--opsional)
5. [Nginx Reverse Proxy (disarankan)](#5-nginx-reverse-proxy-disarankan)
6. [Verifikasi API](#6-verifikasi-api)
7. [Operasional Harian](#7-operasional-harian)
8. [Troubleshooting](#8-troubleshooting)

---

## 1. Prasyarat

### Local & VPS

- **Python 3.12** (direkomendasikan; cocok dengan `Dockerfile`)
- Akses internet (untuk `pip install` dan unduh model AI)
- Minimal **2 GB RAM** (lebih aman 4 GB) — model InsightFace + ONNX butuh memori
- Disk bebas **~2 GB** untuk model

### VPS tambahan

- Ubuntu 22.04 / 24.04 LTS (contoh di panduan ini)
- User dengan akses `sudo`
- Port `9000` terbuka ke aplikasi backend (atau hanya `127.0.0.1` jika pakai Nginx)
- Git

### Dependensi sistem (Linux)

```bash
sudo apt update
sudo apt install -y python3.12 python3.12-venv python3-pip \
  build-essential libglib2.0-0 libsm6 libxrender1 libxext6 \
  curl git
```

> **Windows (local):** instal [Python 3.12](https://www.python.org/downloads/) dan pastikan opsi *Add to PATH* aktif. Untuk build beberapa paket, sediakan [Build Tools for Visual Studio](https://visualstudio.microsoft.com/visual-cpp-build-tools/) bila `pip install` gagal.

---

## 2. Setup Local

### 2.1 Clone / buka proyek

```bash
cd /path/ke/workspace
git clone <repo-url> face-recog-service
cd face-recog-service
```

Atau langsung masuk ke folder proyek yang sudah ada.

### 2.2 Buat virtual environment

**Linux / macOS:**

```bash
python3.12 -m venv venv
source venv/bin/activate
```

**Windows (PowerShell):**

```powershell
py -3.12 -m venv venv
.\venv\Scripts\Activate.ps1
```

### 2.3 Install dependensi Python

```bash
pip install --upgrade pip
pip install -r requirements.txt
```

### 2.4 Buat file `.env`

Salin dari contoh di bawah (sesuaikan nilai):

```env
API_KEY=secret-key-change-me
SIM_THRESHOLD=0.60
MIN_QUALITY_SCORE=50.0
BLUR_THRESHOLD=50.0
BRIGHTNESS_THRESHOLD=50.0
LIVENESS_THRESHOLD=0.60
MODELS_ROOT=./models
```

| Variabel | Keterangan |
| :--- | :--- |
| `API_KEY` | Wajib diganti di production |
| `SIM_THRESHOLD` | Cosine similarity minimum untuk `matched` |
| `MIN_QUALITY_SCORE` | Skor kualitas wajah minimum (0–100) |
| `BLUR_THRESHOLD` | Minimum ketajaman (Laplacian variance). **Semakin besar = semakin tajam yang dibutuhkan** |
| `BRIGHTNESS_THRESHOLD` | Minimum kecerahan ROI wajah |
| `LIVENESS_THRESHOLD` | Minimum probabilitas liveness |
| `MODELS_ROOT` | Root folder model AI |

### 2.5 Unduh model AI

```bash
python download_models.py
```

Hasil yang diharapkan:

```text
./models/models/buffalo_l/   # InsightFace detection + recognition
./models/liveness/MiniFASNetV2.onnx
```

### 2.6 Jalankan server (development)

```bash
uvicorn main:app --host 0.0.0.0 --port 9000 --reload
```

Cek:

```bash
curl http://127.0.0.1:9000/health
```

Docs interaktif (opsional): `http://127.0.0.1:9000/docs`

### 2.7 Local dengan Docker (opsional)

```bash
# Sesuaikan API_KEY di docker-compose.yml dulu
docker compose up -d --build
curl http://127.0.0.1:9000/health
```

---

## 3. Setup VPS (Native + PM2)

Path target di VPS:

```text
/var/www/absen/face-recognition-services
```

### 3.1 Siapkan direktori

```bash
sudo mkdir -p /var/www/absen
sudo chown -R $USER:$USER /var/www/absen
```

### 3.2 Clone / deploy kode

**Opsi A — Git clone:**

```bash
cd /var/www/absen
git clone <repo-url> face-recognition-services
cd face-recognition-services
```

**Opsi B — Upload dari local (rsync/scp):**

```bash
# Dari mesin local
rsync -avz --exclude 'venv' --exclude '.git' --exclude '__pycache__' --exclude 'models' \
  ./ user@VPS_IP:/var/www/absen/face-recognition-services/
```

Lalu di VPS:

```bash
cd /var/www/absen/face-recognition-services
```

### 3.3 Install dependensi sistem

```bash
sudo apt update
sudo apt install -y python3.12 python3.12-venv python3-pip \
  build-essential libglib2.0-0 libsm6 libxrender1 libxext6 \
  curl git
```

### 3.4 Virtualenv + pip

```bash
cd /var/www/absen/face-recognition-services
python3.12 -m venv venv
source venv/bin/activate
pip install --upgrade pip
pip install -r requirements.txt
```

### 3.5 File `.env` di VPS

```bash
nano /var/www/absen/face-recognition-services/.env
```

Contoh production:

```env
API_KEY=ganti_dengan_kunci_kuat_acak
SIM_THRESHOLD=0.60
MIN_QUALITY_SCORE=50.0
BLUR_THRESHOLD=50.0
BRIGHTNESS_THRESHOLD=50.0
LIVENESS_THRESHOLD=0.60
MODELS_ROOT=./models
```

```bash
chmod 600 .env
```

### 3.6 Unduh model AI

```bash
cd /var/www/absen/face-recognition-services
source venv/bin/activate
python download_models.py
```

Pastikan folder model ada:

```bash
ls -la models/models/buffalo_l/
ls -la models/liveness/MiniFASNetV2.onnx
```

### 3.7 Uji jalan manual dulu

```bash
cd /var/www/absen/face-recognition-services
source venv/bin/activate
gunicorn -w 2 -k uvicorn.workers.UvicornWorker -b 127.0.0.1:9000 main:app
```

Di terminal lain:

```bash
curl http://127.0.0.1:9000/health
```

Kalau sehat, hentikan proses (`Ctrl+C`), lanjut ke PM2.

> **Catatan worker:** setiap worker Gunicorn memuat model ke RAM. Mulai dengan `-w 2`. Jika RAM terbatas (~2 GB), gunakan `-w 1`.

### 3.8 Install Node.js + PM2

PM2 dipakai untuk keep-alive, auto-restart, dan log (sesuai pola operasional yang sudah dipakai: proses `face-api`).

```bash
# Node.js 20 LTS (contoh via NodeSource)
curl -fsSL https://deb.nodesource.com/setup_20.x | sudo -E bash -
sudo apt install -y nodejs
sudo npm install -g pm2
```

### 3.9 Jalankan dengan PM2

Dari folder proyek:

```bash
cd /var/www/absen/face-recognition-services
```

**Cara 1 — perintah langsung (cepat):**

```bash
cd /var/www/face-recognition

pm2 start .venv/bin/gunicorn \
  --name face-recognition \
  --interpreter none \
  -- \
  -k uvicorn.workers.UvicornWorker \
  -w 2 \
  -b 0.0.0.0:9000 \
  app.main:app
```

**Cara 2 — file ecosystem (lebih rapi, disarankan):**

Buat file `ecosystem.config.cjs`:

```javascript
module.exports = {
  apps: [
    {
      name: "face-api",
      cwd: "/var/www/absen/face-recognition-services",
      script: "./venv/bin/gunicorn",
      interpreter: "none",
      args: "-w 2 -k uvicorn.workers.UvicornWorker -b 127.0.0.1:9000 main:app",
      env: {
        // Opsional: override; preferensi utama tetap file .env
      },
      max_memory_restart: "1500M",
      autorestart: true,
    },
  ],
};
```

Lalu:

```bash
pm2 start ecosystem.config.cjs
```

### 3.10 Persistensi PM2 (boot VPS)

```bash
pm2 save
pm2 startup
# Jalankan perintah sudo yang ditampilkan oleh `pm2 startup`
```

### 3.11 Cek status & log

```bash
pm2 status
pm2 show face-api
pm2 logs face-api
pm2 logs face-api --lines 200
```

---

## 4. Setup VPS (Docker — opsional)

Jika lebih suka container:

```bash
cd /var/www/absen/face-recognition-services

# Edit environment di docker-compose.yml (API_KEY, threshold, dll.)
nano docker-compose.yml

docker compose up -d --build
docker compose ps
curl http://127.0.0.1:9000/health
```

Update kode:

```bash
cd /var/www/absen/face-recognition-services
git pull   # jika pakai git
docker compose up -d --build
```

> Jangan jalankan **PM2 native** dan **Docker** bersamaan di port `9000` yang sama.

---

## 5. Nginx Reverse Proxy (disarankan)

Agar backend (Laravel, dll.) memanggil lewat domain/path internal tanpa buka port 9000 ke publik.

Contoh snippet Nginx:

```nginx
server {
    listen 80;
    server_name face-api.example.com;   # atau pakai location di server absensi

    client_max_body_size 10M;

    location / {
        proxy_pass http://127.0.0.1:9000;
        proxy_http_version 1.1;
        proxy_set_header Host $host;
        proxy_set_header X-Real-IP $remote_addr;
        proxy_set_header X-Forwarded-For $proxy_add_x_forwarded_for;
        proxy_set_header X-Forwarded-Proto $scheme;
        proxy_read_timeout 60s;
    }
}
```

Atau sebagai path di server absensi yang sama:

```nginx
location /face-api/ {
    proxy_pass http://127.0.0.1:9000/;
    proxy_set_header Host $host;
    proxy_set_header X-Real-IP $remote_addr;
    client_max_body_size 10M;
    proxy_read_timeout 60s;
}
```

Reload Nginx:

```bash
sudo nginx -t && sudo systemctl reload nginx
```

Dari aplikasi backend, arahkan base URL ke:

- `http://127.0.0.1:9000` (sama mesin, tanpa Nginx), atau
- `https://face-api.example.com` / `https://domain-absensi/face-api` (dengan Nginx + SSL)

---

## 6. Verifikasi API

### Health (tanpa API key)

```bash
curl http://127.0.0.1:9000/health
```

### Register face

```bash
curl -X POST http://127.0.0.1:9000/register-face \
  -H "X-API-KEY: isi_api_key_dari_env" \
  -F "files=@face1.jpg" \
  -F "files=@face2.jpg" \
  -F "files=@face3.jpg" \
  -F "files=@face4.jpg" \
  -F "files=@face5.jpg"
```

### Verify face

```bash
curl -X POST http://127.0.0.1:9000/verify-face \
  -H "X-API-KEY: isi_api_key_dari_env" \
  -F "photo=@verify.jpg" \
  -F 'embedding=[0.01,-0.02, ... 512 floats ...]'
```

---

## 7. Operasional Harian

### Update kode di VPS (native + PM2)

```bash
cd /var/www/absen/face-recognition-services
source venv/bin/activate

git pull
pip install -r requirements.txt   # jika requirements berubah
# python download_models.py       # hanya jika model baru / corrupt

pm2 restart face-api
pm2 logs face-api --lines 50
```

### Perintah PM2 yang sering dipakai

| Perintah | Fungsi |
| :--- | :--- |
| `pm2 status` | Status proses |
| `pm2 restart face-api` | Restart layanan |
| `pm2 stop face-api` | Stop |
| `pm2 logs face-api` | Follow log |
| `pm2 logs face-api --lines 200` | Lihat N baris terakhir |
| `pm2 flush` | Kosongkan log PM2 |

### Backup yang penting

- File `.env` (jangan commit ke git)
- Folder `models/` jika tidak ingin unduh ulang (besar)

---

## 8. Troubleshooting

### Port sudah dipakai

```bash
sudo ss -tlnp | grep 9000
# atau
sudo lsof -i :9000
```

Hentikan proses lama / ganti bind port di PM2 args.

### Model tidak ketemu

Gejala: gagal startup / error `Liveness model not found` / InsightFace model missing.

```bash
cd /var/www/absen/face-recognition-services
source venv/bin/activate
python download_models.py
ls models/models/buffalo_l/
ls models/liveness/
pm2 restart face-api
```

### `face not detected` / register 400

Bukan selalu masalah server. Sering karena salah satu dari 5 foto tidak terdeteksi wajah (web camera jelek, gelap, kepotong). Cek response `detail` dan log:

```bash
pm2 logs face-api --lines 100
```

### RAM / OOM

Turunkan worker:

```bash
pm2 delete face-api
pm2 start ./venv/bin/gunicorn --name face-api --interpreter none -- \
  -w 1 -k uvicorn.workers.UvicornWorker -b 127.0.0.1:9000 main:app
pm2 save
```

### Permission folder

```bash
sudo chown -R $USER:$USER /var/www/absen/face-recognition-services
```

### OpenCV / library hilang di Linux

```bash
sudo apt install -y libglib2.0-0 libsm6 libxrender1 libxext6
```

### Error 400 tidak muncul detail di PM2 log

Middleware hanya mencatat status HTTP. Pesan lengkap ada di body response (`detail`). Untuk debugging client, selalu log response API di aplikasi pemanggil (Laravel/dll.).

---

## Ringkasan Cepat VPS

```bash
# 1. Kode
sudo mkdir -p /var/www/absen && sudo chown -R $USER:$USER /var/www/absen
cd /var/www/absen && git clone <repo-url> face-recognition-services
cd /var/www/absen/face-recognition-services

# 2. Python
python3.12 -m venv venv && source venv/bin/activate
pip install --upgrade pip && pip install -r requirements.txt

# 3. Config + model
nano .env
python download_models.py

# 4. PM2
pm2 start ./venv/bin/gunicorn --name face-api --interpreter none -- \
  -w 2 -k uvicorn.workers.UvicornWorker -b 127.0.0.1:9000 main:app
pm2 save && pm2 startup

# 5. Cek
curl http://127.0.0.1:9000/health
```

Selesai — layanan siap dipanggil dari aplikasi absensi di mesin yang sama via `http://127.0.0.1:9000`.
