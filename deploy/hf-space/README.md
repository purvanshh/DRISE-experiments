---
title: DRISE Document Parser API
emoji: 🧾
colorFrom: indigo
colorTo: green
sdk: docker
app_port: 7860
pinned: false
license: mit
short_description: Receipt/invoice image or PDF → validated structured JSON
models:
  - purvanshh/drise-layoutlmv3-cord-funsd
---

# DRISE Document Parser API

FastAPI service for [DRISE](https://github.com/purvanshh/DRISE-experiments):
PaddleOCR → fine-tuned LayoutLMv3 ([model card](https://huggingface.co/purvanshh/drise-layoutlmv3-cord-funsd))
→ deterministic normalization, validation and cross-field constraints.

- Interactive docs: `/docs`
- `GET /health`
- `POST /parse-document` (multipart `file`: PDF, PNG, JPEG, TIFF)
- `POST /parse-batch` (multipart `files`)

```bash
curl -X POST "https://purvanshh-drise-api.hf.space/parse-document" -F "file=@receipt.jpg"
```

Runs on free CPU hardware: expect ~1–3 s per page, and a 1–2 minute cold start
after the Space has been asleep. Public demo limits: 10 MB per file, 5 PDF pages,
3 files per batch, 120 requests/minute in total.
