# Face Recognition API Microservice

Layanan mikro (microservice) REST API untuk deteksi wajah, analisis kualitas wajah, estimasi pose kepala, deteksi keaktifan wujud (liveness detection), serta pencocokan wajah (face recognition). Layanan ini dirancang khusus untuk diintegrasikan dengan aplikasi backend (seperti Laravel) secara aman, efisien, dan siap produksi.

---

## Fitur Utama

- **Deteksi & Alignment Wajah**: Menggunakan model `buffalo_l` dari InsightFace (RetinaFace/SCRFD).
- **Pengukuran Kualitas Wajah**:
  - Deteksi gambar buram (blur) dengan variansi Laplacian.
  - Deteksi kecerahan (brightness) untuk mencegah foto yang terlalu gelap.
  - Skor kualitas gabungan (skala 0-100) berdasarkan kejelasan, orientasi wajah, dan kepercayaan deteksi.
- **Deteksi Liveness (Anti-Spoofing)**: Menggunakan model ringan `MiniFASNetV2` berbasis ONNX Runtime untuk mencegah serangan spoofing (cetak foto atau layar gadget).
- **Estimasi Pose Kepala**: Menghitung sudut *pitch*, *yaw*, dan *roll* menggunakan OpenCV `solvePnP` untuk memastikan orientasi wajah menghadap ke depan.
- **Pencocokan Wajah**: Ekstraksi 512-float embedding wajah dengan pencocokan berbasis Cosine Similarity.
- **Keamanan Ketat**: Autentikasi API Key lewat header, pembatasan ukuran berkas (maksimal 5 MB), serta validasi ekstensi gambar (`jpg`, `jpeg`, `png`).
- **Skalabilitas & Kinerja**: Model di-load sekali saat startup (Singleton), mendukung konkurensi dengan Gunicorn + Uvicorn workers, dengan target latensi `<500ms` untuk satu wajah pada CPU.

---

## Struktur Proyek

```text
app/
  api/
    __init__.py
    auth.py          # Autentikasi API Key
    endpoints.py     # Kontroler endpoint API
  config/
    __init__.py
    settings.py      # Pengaturan konfigurasi & ENV
  models/
    __init__.py
  schemas/
    __init__.py
    face.py          # Schema request & response (Pydantic)
  services/
    __init__.py
    face_service.py  # Logika bisnis pencocokan & kualitas wajah
    liveness_service.py # Logika bisnis deteksi keaktifan wujud
  utils/
    __init__.py
    errors.py        # Exception handling kustom
    image.py         # Validasi & decoding gambar
    logger.py        # Logging request, response time, & error
    pose.py          # Estimasi pose kepala
    quality.py       # Pengecekan blur, kecerahan, & skor kualitas
main.py              # Entry point aplikasi FastAPI
requirements.txt     # Dependensi Python
Dockerfile           # Konfigurasi Docker (Production-ready)
docker-compose.yml   # Orkestrasi Docker Compose
download_models.py   # Script pre-download model saat build Docker
README.md            # Dokumentasi panduan lengkap
```

---

## Variabel Lingkungan (Environment Variables)

Variabel berikut dapat dikonfigurasi melalui berkas `.env` atau langsung di dalam sistem (misal lewat Docker Compose):

| Variabel | Tipe Data | Nilai Default | Deskripsi |
| :--- | :--- | :--- | :--- |
| `API_KEY` | String | `secret-key-change-me` | Kunci API untuk endpoint face dan readiness (kecuali `/health`). |
| `GALLERY_SYNC_KEY` | String | kosong | Kunci terpisah untuk endpoint internal replace gallery. Wajib di produksi. |
| `GALLERY_STORE_PATH` | String | `./data/face-galleries.json` | Snapshot gallery atomic yang dipersistenkan. |
| `GALLERY_MAX_AGE_SECONDS` | Integer | `900` | Umur maksimum gallery agar readiness dan identify tetap aktif. |
| `DEFAULT_SITE_CODE` | String | `HOTEL-HADITH` | Site default untuk readiness/operator check. |
| `MODEL_VERSION` | String | `buffalo_l-v1` | Metadata versi model pada response identify. |
| `SIM_THRESHOLD` | Float | `0.80` | Batas minimum kecocokan wajah (Cosine Similarity) untuk dianggap "matched". |
| `MIN_QUALITY_SCORE` | Float | `60.0` | Batas minimum skor kualitas wajah (0 - 100). |
| `BLUR_THRESHOLD` | Float | `80.0` | Batas minimum kejelasan wajah (variansi Laplacian). Di bawah ini dianggap buram. |
| `BRIGHTNESS_THRESHOLD`| Float | `50.0` | Batas minimum rata-rata kecerahan wajah (0-255). Di bawah ini dianggap terlalu gelap. |
| `LIVENESS_THRESHOLD` | Float | `0.01` | Batas minimum nilai probabilitas keaktifan wajah (liveness). |
| `MODELS_ROOT` | String | `./models` | Lokasi direktori penyimpanan model-model AI (`.onnx`). |

---

## Cara Menjalankan Menggunakan Docker (Sangat Direkomendasikan)

Docker adalah metode terbaik karena semua dependensi sistem, model AI, dan lingkungan C++ runtime (untuk ONNX) sudah dipaketkan ke dalam image secara mandiri.

### 1. Menggunakan Docker Compose

1. Buka berkas `docker-compose.yml` dan sesuaikan nilai `API_KEY` sesuai preferensi Anda.
2. Jalankan perintah berikut untuk mem-build dan menjalankan kontainer:
   ```bash
   docker compose up -d --build
   ```
3. Docker akan otomatis mengunduh dependensi base, mengunduh model AI (buffalo_l & MiniFASNetV2) di fase build, dan menjalankan aplikasi di port `8000`.

### 2. Menggunakan Docker CLI Manual

Jika ingin menjalankan tanpa Docker Compose:

1. Build Docker image:
   ```bash
   docker build -t egi-face-recog-service .
   ```
2. Jalankan kontainer dengan memetakan port `8000` dan menyuntikkan variabel lingkungan:
   ```bash
   docker run -d --name egi-face-recog -p 8000:8000 -e API_KEY=my_secure_api_key_123 -e SIM_THRESHOLD=0.80 egi-face-recog-service
   ```

---

## Cara Menjalankan Tanpa Docker (Local Development)

### Prasyarat
- Python 3.12
- C++ Compiler (Build Tools) diinstal di sistem Anda (diperlukan untuk build beberapa dependensi biner InsightFace).

### Langkah-langkah:

1. Buat virtual environment dan aktifkan:
   - **Windows (PowerShell):**
     ```powershell
     python -m venv venv
     .\venv\Scripts\Activate.ps1
     ```
   - **Linux / macOS:**
     ```bash
     python3 -m venv venv
     source venv/bin/activate
     ```

2. Instal dependensi dari `requirements.txt`:
   ```bash
   pip install --upgrade pip
   pip install -r requirements.txt
   ```

3. Jalankan script untuk mengunduh model AI secara lokal:
   ```bash
   python download_models.py
   ```
   *Catatan: Model InsightFace akan disimpan di `./models/models/` dan model liveness disimpan di `./models/liveness/`.*

4. Jalankan server pembangunan local menggunakan Uvicorn:
   ```bash
   uvicorn main:app --host 0.0.0.0 --port 8000 --reload
   ```

---

## Dokumentasi Endpoint API

### 1. Health Check
Mengecek status kesehatan server, versi aplikasi, model yang aktif, dan waktu aktif (uptime) server. Endpoint ini **tidak** membutuhkan API Key.

- **HTTP Method**: `GET`
- **URL**: `/health`
- **Response (200 OK)**:
  ```json
  {
    "status": "healthy",
    "version": "1.0.0",
    "model": "InsightFace (buffalo_l) + MiniFASNetV2 Liveness",
    "uptime": "0d 1h 15m 30s"
  }
  ```

---

### 2. Register Face
Mendaftarkan wajah user dengan mengirimkan tepat 5 foto wajah berbeda. API akan memeriksa kualitas foto, memverifikasi tidak ada spoofing (keaslian), mengekstraksi embedding, dan mengembalikan rata-rata 512-float vector yang telah dinormalisasi.

- **HTTP Method**: `POST`
- **URL**: `/register-face`
- **Headers**:
  - `X-API-KEY: <API_KEY_ANDA>` atau `Authorization: Bearer <API_KEY_ANDA>`
- **Body (`multipart/form-data`)**:
  - `files`: Mengirimkan 5 file gambar wajah (JPG/JPEG/PNG). Gunakan key name `files` (sebagai array).
- **Response (200 OK)**:
  ```json
  {
    "success": true,
    "embedding": [
      0.012345,
      -0.098765,
      ... 512 float ...
    ],
    "quality_score": 92
  }
  ```

- **Skenario Error**:
  - `400 Bad Request` (Jika berkas tidak tepat 5 buah, wajah tidak ditemukan, terdapat lebih dari satu wajah dalam satu foto, gambar buram, gelap, atau kualitas rendah).
  - Contoh Response Error:
    ```json
    {
      "success": false,
      "detail": "Face image is too blurry (sharpness: 43.2, required: >=80.0)."
    }
    ```

---

### 3. Verify Face
Memverifikasi wajah dengan membandingkan foto wajah saat ini (*live capture*) dengan embedding wajah terdaftar.

- **HTTP Method**: `POST`
- **URL**: `/verify-face`
- **Headers**:
  - `X-API-KEY: <API_KEY_ANDA>` atau `Authorization: Bearer <API_KEY_ANDA>`
- **Body (`multipart/form-data`)**:
  - `photo`: File gambar wajah saat ini (JPG/JPEG/PNG).
  - `embedding`: String JSON array berisikan 512-float wajah terdaftar (contoh: `[0.0123,-0.0987,...]`).
- **Response (200 OK)**:
  ```json
  {
    "matched": true,
    "similarity": 0.8945,
    "liveness": true
  }
  ```

- **Aturan Pencocokan**:
  - `matched` akan bernilai `true` jika nilai `similarity` lebih besar atau sama dengan `SIM_THRESHOLD` (default `0.80`).
  - `liveness` bernilai `true` jika gambar yang dikirim lolos deteksi anti-spoofing (bukan berupa cetakan kertas atau replika layar gawai).

---

## Contoh Request cURL

### 1. Mengecek Health Check
```bash
curl -X GET http://localhost:8000/health
```

### 2. Register Face (Mengirimkan 5 Berkas)
```bash
curl -X POST http://localhost:8000/register-face \
  -H "X-API-KEY: my_secure_api_key_123" \
  -F "files=@face1.jpg" \
  -F "files=@face2.jpg" \
  -F "files=@face3.jpg" \
  -F "files=@face4.jpg" \
  -F "files=@face5.jpg"
```

### 3. Verify Face (Mengirimkan Berkas & Array Embedding Terdaftar)
```bash
curl -X POST http://localhost:8000/verify-face \
  -H "Authorization: Bearer my_secure_api_key_123" \
  -F "photo=@current_capture.jpg" \
  -F 'embedding=[0.012,-0.098,...512 float...]'
```

---

## Contoh Request Postman

Untuk melakukan pengujian di Postman:

1. **GET `/health`**:
   - Metode: `GET`
   - URL: `http://localhost:8000/health`

2. **POST `/register-face`**:
   - Metode: `POST`
   - URL: `http://localhost:8000/register-face`
   - Headers: Tambahkan Key `X-API-KEY` dengan value `my_secure_api_key_123`.
   - Body: Pilih **form-data**.
     - Tambahkan Key `files` sebanyak 5 baris. Ubah tipe data kolom Key menjadi **File**, lalu unggah 5 berkas foto wajah Anda.

3. **POST `/verify-face`**:
   - Metode: `POST`
   - URL: `http://localhost:8000/verify-face`
   - Headers: Tambahkan Key `X-API-KEY` dengan value `my_secure_api_key_123`.
   - Body: Pilih **form-data**.
     - Baris 1: Key `photo` (tipe **File**), unggah berkas foto wajah.
     - Baris 2: Key `embedding` (tipe **Text**), masukkan string array JSON embedding 512 float (misal `[0.0123,-0.0543,...]`).

---

## Panduan Integrasi dengan Laravel

Di Laravel, Anda dapat menggunakan HTTP Client bawaan (`Illuminate\Support\Facades\Http`) untuk memanggil API Python ini.

### 1. Tambahkan Konfigurasi `.env` di Laravel
```env
FACE_API_URL=http://localhost:8000
FACE_API_KEY=my_secure_api_key_123
```

### 2. Implementasi Registrasi Wajah di Service/Controller Laravel
```php
<?php

namespace App\Services;

use Illuminate\Support\Facades\Http;
use Illuminate\Http\UploadedFile;
use Illuminate\Support\Facades\Log;
use Exception;

class FaceRecognitionService
{
    protected string $apiUrl;
    protected string $apiKey;

    public function __construct()
    {
        $this->apiUrl = rtrim(config('services.face_api.url', env('FACE_API_URL')), '/');
        $this->apiKey = config('services.face_api.key', env('FACE_API_KEY'));
    }

    /**
     * Daftarkan wajah user dengan 5 foto.
     * 
     * @param array<UploadedFile> $files
     * @return array
     * @throws Exception
     */
    public function registerFace(array $files): array
    {
        if (count($files) !== 5) {
            throw new Exception("Jumlah foto harus tepat 5 berkas gambar.");
        }

        $request = Http::withHeaders([
            'X-API-KEY' => $this->apiKey
        ]);

        // Lampirkan 5 berkas ke multipart form request
        foreach ($files as $index => $file) {
            $request->attach(
                'files', // Diparse sebagai list/array oleh FastAPI
                file_get_contents($file->getRealPath()),
                $file->getClientOriginalName()
            );
        }

        $response = $request->post("{$this->apiUrl}/register-face");

        if ($response->failed()) {
            $errorDetail = $response->json('detail') ?? "Gagal memproses registrasi wajah.";
            Log::error("Face API Registration Failed: " . $errorDetail);
            throw new Exception($errorDetail);
        }

        return $response->json(); // Mengembalikan ['success' => true, 'embedding' => [...], 'quality_score' => 98]
    }

    /**
     * Verifikasi wajah saat absen dengan database embedding terdaftar.
     * 
     * @param UploadedFile $photo
     * @param array $registeredEmbedding
     * @return array
     * @throws Exception
     */
    public function verifyFace(UploadedFile $photo, array $registeredEmbedding): array
    {
        $response = Http::withHeaders([
            'X-API-KEY' => $this->apiKey
        ])->attach(
            'photo',
            file_get_contents($photo->getRealPath()),
            $photo->getClientOriginalName()
        )->asMultipart()
        ->post("{$this->apiUrl}/verify-face", [
            'embedding' => json_encode($registeredEmbedding)
        ]);

        if ($response->failed()) {
            $errorDetail = $response->json('detail') ?? "Gagal memproses verifikasi wajah.";
            Log::error("Face API Verification Failed: " . $errorDetail);
            throw new Exception($errorDetail);
        }

        return $response->json(); // Mengembalikan ['matched' => true, 'similarity' => 0.92, 'liveness' => true]
    }
}
```

---

## Panduan Deployment Produksi

Untuk mendeploy microservice ini di server VPS / Cloud produksi:

### 1. Sumber Daya yang Direkomendasikan
- **CPU**: Minimal 2 Core vCPU (Rekomendasi AMD EPYC / Intel Xeon terbaru untuk kalkulasi tensor yang lebih cepat).
- **RAM**: Minimal 2 GB RAM (Sisa memori setelah OS minimal 1.5 GB untuk menampung bobot model neural network InsightFace dan Liveness).
- **Storage**: SSD minimal 5 GB.

### 2. Langkah Deployment Menggunakan Docker (VPS Bersih)

1. Pasang Docker & Git pada VPS target Anda.
2. Clone repository project ini pada direktori `/var/www/face-api`.
3. Buat berkas `.env` produksi:
   ```env
   API_KEY=KunciKeamananSangatRahasiaDanPanjang123!!
   GALLERY_SYNC_KEY=KunciBerbedaUntukSinkronisasiGallery123!!
   GALLERY_STORE_PATH=/app/data/face-galleries.json
   DEFAULT_SITE_CODE=HOTEL-HADITH
   GALLERY_MAX_AGE_SECONDS=900
   MODEL_VERSION=buffalo_l-v1
   SIM_THRESHOLD=0.80
   MIN_QUALITY_SCORE=60.0
   BLUR_THRESHOLD=80.0
   BRIGHTNESS_THRESHOLD=50.0
   LIVENESS_THRESHOLD=0.01
   ```
4. Jalankan build kontainer produksi:
   ```bash
   docker compose up -d --build
   ```
5. Kontainer berjalan di pelabuhan internal `8000`. Direkomendasikan menggunakan Nginx sebagai Reverse Proxy dan mengaktifkan SSL (HTTPS) menggunakan Certbot Let's Encrypt untuk mengamankan data transmisi gambar.

### 3. Konfigurasi Nginx Reverse Proxy (SSL)
```nginx
server {
    listen 80;
    server_name face-api.domainanda.com;
    return 301 https://$server_name$request_uri;
}

server {
    listen 443 ssl;
    server_name face-api.domainanda.com;

    ssl_certificate /etc/letsencrypt/live/face-api.domainanda.com/fullchain.pem;
    ssl_certificate_key /etc/letsencrypt/live/face-api.domainanda.com/privkey.pem;

    client_max_body_size 25M; # Batas maksimum payload agar upload gambar lancar

    location / {
        proxy_pass http://127.0.0.1:8000;
        proxy_set_header Host $host;
        proxy_set_header X-Real-IP $remote_addr;
        proxy_set_header X-Forwarded-For $proxy_add_x_forwarded_for;
        proxy_set_header X-Forwarded-Proto $scheme;
    }
}
```
Dengan konfigurasi ini, Laravel dan aplikasi client lainnya dapat mengakses API secara aman via HTTPS.

---

## Kontrak Kiosk 1:N dan Sinkronisasi Gallery

Kiosk tidak melakukan login employee dan tidak memilih aksi clock-in atau
clock-out. IMS mengirim foto ke service ini setelah geofence dan aturan
attendance diverifikasi di server IMS.

### Readiness

`GET /health` hanya memeriksa apakah proses hidup dan tidak membutuhkan API
key. Gunakan `GET /health/ready` dengan `X-API-KEY` dan, bila perlu,
`X-SITE-CODE` untuk release gate. Readiness memeriksa model InsightFace,
liveness, capability `identify_face`, serta gallery site yang tidak kosong dan
belum melewati `GALLERY_MAX_AGE_SECONDS`.

### Identify face

`POST /identify-face` menggunakan `multipart/form-data` dengan field `photo`.
Request wajib membawa `X-API-KEY`, `X-SITE-CODE`, dan sebaiknya
`X-REQUEST-ID`. Site scope berasal dari server IMS, bukan input langsung dari
browser tablet.

Response sukses selalu menjaga kontrak berikut:

```json
{
  "matched": true,
  "liveness": true,
  "similarity": 0.91,
  "employee_id": "123",
  "reason_code": null,
  "model_version": "buffalo_l-v1",
  "gallery_version": "sha256..."
}
```

`400/422` berarti foto tidak dapat diproses (misalnya tidak ada wajah,
multiple faces, kualitas rendah, atau invalid image). `503` berarti model atau
gallery belum siap. Tidak ada attendance yang dibuat oleh service face.

### Replace gallery

IMS mengirim snapshot lengkap ke endpoint internal berikut:

`PUT /internal/v1/galleries/{site_code}`

Endpoint ini hanya menerima `X-GALLERY-SYNC-KEY` dan payload berisi `version`
serta `entries` dengan embedding 512 float. Index baru divalidasi dan dibangun
sebelum file snapshot diganti secara atomic. Jika snapshot baru invalid, index
terakhir yang valid tetap dipakai.

File gallery berada di `GALLERY_STORE_PATH` dan harus dipasang pada volume
persisten. Embedding tidak pernah ditulis ke log. Sinkronisasi lengkap dapat
dijalankan dari IMS menggunakan `php artisan faces:sync-gallery --site=HOTEL-HADITH`
dan dijadwalkan setiap lima menit untuk rekonsiliasi.

### Environment produksi tambahan

```env
GALLERY_SYNC_KEY=gunakan-kunci-terpisah-dari-API_KEY
GALLERY_STORE_PATH=/app/data/face-galleries.json
DEFAULT_SITE_CODE=HOTEL-HADITH
GALLERY_MAX_AGE_SECONDS=900
MODEL_VERSION=buffalo_l-v1
```

Sebelum canary kiosk, periksa `/openapi.json`, `/health/ready`, dan lakukan
satu gallery sync. Jangan menganggap HTTP `404` sebagai gangguan sementara:
status itu berarti capability atau deployment contract belum tersedia.
