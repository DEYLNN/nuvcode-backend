# ENV Cross-Check — pre-push

Terakhir di-audit: 2026-12-26. Cakupan: semua var yang dibaca kode vs `.env` vs `.env.example`.

Cara verifikasi ulang (harus 0 output di bagian pertama):

```bash
# 1. Var yang dibaca kode tapi tidak terdokumentasi di .env.example
comm -23 \
  <(grep -rhoE '"(NUV_[A-Z0-9_]+|BJT_[A-Z0-9_]+|RUST_LOG[A-Z0-9_]*)"' src --include=*.rs \
    | tr -d '"' | sort -u) \
  <(grep -oE '^(# ?)?[A-Z][A-Z0-9_]+' .env.example | sed -E 's/^# ?//' | sort -u)

# 2. Var yang ada di .env tapi tidak ada di .env.example
comm -23 \
  <(grep -oE '^[A-Z][A-Z0-9_]+' .env | sort -u) \
  <(grep -oE '^(# ?)?[A-Z][A-Z0-9_]+' .env.example | sed -E 's/^# ?//' | sort -u)
```

Status saat audit: **keduanya kosong** — 29 var yang dibaca kode semuanya terdokumentasi.

---

## 1. Var baru yang ditambahkan sesi ini

| Var | Default kode | Nilai `.env` | Catatan |
|---|---|---|---|
| `NUV_BRNA_RPM` | 45 | 45 | per key. Sebelumnya di `.env` = 50, diturunkan ke default. |
| `NUV_BRNA_CONCURRENCY` | 3 | 5 | **baru di kode sesi ini** (sebelumnya hardcode 3). Per key, bukan global. |

Dua-duanya ikut di-restart dan terverifikasi aktif via `/proc/<pid>/environ`. Burst 8 request paralel → 8/8 HTTP 200, 0 `pool saturated`.

## 2. Content filter — kode lama, tapi `.env` baru mengaktifkan

Var ini sudah ada di kode sejak fase filter sebelumnya; yang berubah hanya nilainya di `.env` (`disabled` → `sanitize`). Sudah masuk `.env.example` sebagai dokumentasi, nilai aktif tetap `disabled` (aman untuk dev).

| Var | `.env` |
|---|---|
| `NUV_BRNA_SAVANT_FILTER_MODE` | `sanitize` |
| `NUV_BRNA_DEEPSEEK_FILTER_MODE` | `sanitize` |
| `NUV_BRNA_DEEPSEEK_1017_PREFIX_FILTER_MODE` | `sanitize` |
| `BJT_CONTENT_FILTER_DEEPSEEK_V4_FLASH_0731_UNCENSORED` | `sanitize` |
| `BJT_CONTENT_FILTER_DEEPSEEK_V4_1_FLASH_1017_UNCENSORED` | `sanitize` |
| `BJT_CONTENT_FILTER_DEEPSEEK_V4_1_FLASH_1214` | `sanitize` |

Mode yang dikenal: `disabled` | `observe_only` | `sanitize`. Filter hanya aktif kalau nilainya persis `sanitize`.

## 3. Var yang dibaca kode dengan default — tidak wajib ada di `.env`

Kalau butuh override, tambahkan sendiri; kalau tidak, default di bawah yang dipakai.

| Var | Default | Sumber |
|---|---|---|
| `NUV_BJT_WINDOW_SECS` | 600 | `src/providers/apikey/bjt/guard.rs` |
| `NUV_BJT_MAX_REQ_PER_WINDOW` | 40 | sama |
| `NUV_BJT_MAX_MODELS_PER_WINDOW` | 3 | sama |
| `NUV_BRNA_BUSY_WAIT_SECS` | 20 | `baruna_dev/constants.rs` |
| `NUV_CLP_RPM` | 45 | `claudepeak/constants.rs` |
| `NUV_CLP_CONCURRENCY` | lihat constants | sama |
| `NUV_CLP_BUSY_WAIT_SECS` / `NUV_CLP_429_RETRIES` / `NUV_CLP_429_BACKOFF_MS` / `NUV_CLP_429_BACKOFF_MAX_MS` | lihat constants | sama |
| `NUV_MS_RPM` / `NUV_MS_CONCURRENCY` | 10 / lihat constants | `megaseek/constants.rs` |
| `NUV_SOP_RPM` | 10 | `sophnet/constants.rs` |
| `NUV_DEVORA_PEEK_TIMEOUT_SECS` | 60 | `src/api/chat/combo*.rs` |
| `NUV_DEVORA_ROUTE_BUDGET_SECS` | 240 | `src/api/chat/combo_live.rs` |
| `NUV_DEVORA_KEEPALIVE_SECS` | 5 | sama |
| `NUV_DEVORA_RESPONSE_AUDIT` | off | `src/api/chat/combo.rs` — non-empty = aktif |
| `NUV_SERVER__PUBLIC_URL` | — | dipakai untuk link balik; isi kalau di belakang proxy |
| `NUV_AUTH__ADMIN_USERNAME` | `admin` | `src/config/loader.rs` |

## 4. Vision & freepi gate — nol env var

Perubahan ini **tidak menambah satu pun env var**. Semuanya perilaku default di kode:

- `Provider::accepts_images()` di `src/providers/traits.rs` — default `true`, artinya semua provider meneruskan `image_url` / `input_audio` verbatim ke upstream. Model yang tidak sanggup jawab akan menolak sendiri.
- Hanya `freepi` yang override jadi `false` (`src/providers/apikey/freepi/provider.rs`). Request berisi image → 400 lokal `images_not_supported`, upstream tidak di-hit sama sekali (hemat key + quota, karena upstream frp memang menolak image dengan `403 image_input_not_allowed`).
- Gate dipasang di dalam provider (awal `chat_completion` + `chat_completion_stream`), bukan di layer API, supaya jalur combo/node tier loop yang dispatch langsung ke provider juga tertutup.

Kalau nanti ada provider lain yang upstream-nya menolak image, cukup override `accepts_images()` di provider itu — tidak perlu env var, tidak perlu flag per model.

## 5. Peringatan sebelum `git push`

Working tree saat ini **tidak bersih**: 118 file berubah (110 modified, 7 deleted, 2 untracked), jauh lebih luas dari scope vision/frp.

- 7 file `src/providers/apikey/bajingan/*` terhapus — pastikan ini memang provider yang di-retire, bukan kehapus tidak sengaja.
- `src/providers/apikey/bjt/` masih untracked — kalau provider BJT dipakai di production, folder ini **wajib** ikut di-commit, kalau tidak build di server lain akan gagal.
- `docs/BJT_LEGACY_FILTER_ARCHIVE.md` juga untracked.

Rekomendasi: commit bertahap per topik (vision passthrough → freepi gate → bjt provider → brna tuning → env docs), jangan `git add -A` sekali jalan. Kalau ada perubahan yang bukan dari sesi ini, pisahkan dulu.
