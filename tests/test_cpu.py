from pathlib import Path
from fastapi.testclient import TestClient
from backend.cpu import app, busy

client = TestClient(app)
samples = Path(__file__).resolve().parents[1] / "tmp_test"


def test_detector():
    assert client.get("/health").json()["classes"] == ["Real", "Fake"]
    with (samples / "lena.jpg").open("rb") as image:
        result = client.post("/predict", files={"file": image})
    assert result.status_code == 200, result.text
    data = result.json()
    assert data["crop"] == "largest face"
    assert abs(data["fake_score"] + data["real_score"] - 1) < 1e-6
    assert data["label"] in ("REAL", "FAKE", "INCONCLUSIVE")


def test_invalid_uploads_and_concurrency():
    for content, code in [(b"invalid", 400), ((samples / "blank.jpg").read_bytes(), 400),
                          (b"a" * (5 * 1024 * 1024 + 1), 413)]:
        assert client.post("/predict", files={"file": ("image.jpg", content)}).status_code == code
    with busy:
        assert client.post("/predict", files={"file": ("image.jpg", b"x")}).status_code == 429
