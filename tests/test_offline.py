from io import BytesIO
from unittest.mock import patch

import pytest
import requests
from fastapi.testclient import TestClient
from PIL import Image
from backend.main import app
from backend.services import model_service as service
from frontend.utils import api_client


@pytest.mark.parametrize("scores,expected", [([], True), ([.9], True), ([.1,.9], True),
                                             ([.9,.9], True), ([.1,.2], False)])
def test_review(scores, expected):
    results = [{"status":"ok", "fake_probability":p} for p in scores]
    assert bool(service.review_reasons(results, "REAL", .95)) == expected


@pytest.mark.parametrize("failure,error", [(requests.Timeout, api_client.BackendTimeoutError),
                                            (requests.ConnectionError, api_client.BackendConnectionError)])
def test_client(failure,error):
    with patch.object(requests, "post", side_effect=failure), pytest.raises(error):
        api_client.predict(b"x", "a.jpg")


def test_route():
    img = BytesIO()
    Image.new("RGB", (50,50)).save(img, "PNG")
    config = dict(classifier_urls=[], vlm_model="mock",classifier_timeout=1,vlm_timeout=1)
    with TestClient(app) as client, patch.object(service, "load_model", return_value=config), patch.object(
        service, "run_pipeline_from_bytes", side_effect=service.NoFaceDetectedError("No face")):
        for data, status in [(b"bad",400), (b"x"*10485761,413), (img.getvalue(),400)]:
            res = client.post("/predict", files={"file":("a.png",data,"image/png")})
            assert res.status_code == status
        assert res.json()["detail"] == "No face"
