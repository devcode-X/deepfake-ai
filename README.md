# Deepfake AI · image evidence review

[Open Deepfake AI](https://devcode-x.github.io/deepfake-ai/) · [Render app](https://devcodex-ai.onrender.com/#image) · [API health](https://devcodex-ai.onrender.com/health)

Choose a portrait you have permission to analyze. Both modes use the same [quantized vision transformer](docs/NOTICE.txt). They can produce different scores because they crop the image differently.

| Mode | Processing | Limits |
| --- | --- | --- |
| On device (default) | Downloads about 99 MB once and processes a center crop locally | 10 MiB, 16 MP |
| Render AI | Sends the original file after consent and **Send & analyze**. OpenCV selects the largest face. | 5 MiB, 4 MP |

The [shared CPU gateway](https://github.com/devcode-X/AI-STUDY-ASSISTANT/blob/main/gateway.py) accepts a multipart `file` at `https://devcodex-ai.onrender.com/predict`. The free instance may take a minute to wake up or return 429 while busy. Scores cannot establish authenticity. A missing face or unreadable image returns 400.

## Separate Python ensemble

The original FastAPI and Streamlit tool sends derived face imagery to Hugging Face models for multi-model review. It runs separately from the public site.

## Run

Use Python 3.12 in an activated virtual environment from this directory.

```sh
python -m pip install -r requirements-local.txt
python -m pytest tests -q
python -m uvicorn backend.main:app --host 127.0.0.1 --port 8000
```

In another terminal with the same environment run `python -m streamlit run frontend/app.py --server.address 127.0.0.1`. Set `HF_TOKEN` on the backend and restart before inference. See `backend/.env.example` for model options. GET /health checks local configuration only. Model availability, billing and permissions depend on the provider. Run this service privately.

## Interpreting results

POST /predict accepts a static JPEG, PNG or WebP up to 10 MiB and 16 megapixels. Only use images you have permission to share with the provider. The response includes `judge_label`, `review_reasons` and a final `label`.

The service returns **INCONCLUSIVE** if fewer than two scores are available, the range is at least 0.40, the mean is within 0.10 of 0.50, the judge disagrees with the mean, or judge confidence falls below 0.70. These thresholds are heuristics. Self-reported confidence is uncalibrated. Neither REAL nor FAKE establishes authenticity.

The offline tests cover disagreement, missing evidence, malformed input, size limits, missing faces and provider connection errors. They do not measure accuracy. Before changing the thresholds, evaluate on consented, labeled data from multiple sources and report coverage and errors separately by source.


## CPU inference API

Run `python -m pip install -r backend/requirements.txt onnxruntime==1.32.0`, then `python -m uvicorn backend.cpu:app --host 127.0.0.1`. Use POST /predict with multipart field file. GET /health verifies the model checksum. Run `python -m pytest tests/test_cpu.py` with pytest and httpx installed.

The CPU service runs face detection and the bundled quantized ViT on the server without provider credentials. Images are bounded to 5 MiB and 4 MP. Use a request size limit at the ingress as well. The Python ensemble remains available separately. The smoke test checks execution and normalized scores, not accuracy.
