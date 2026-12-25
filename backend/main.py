"""FastAPI entry point for the DeepFake detector backend."""

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from backend.routes.predict import router as predict_router
from backend.services.model_service import load_model


app = FastAPI(
    title="DeepFake Detector API",
    description=(
        "Upload an image and classify it as REAL or FAKE with a Hugging Face "
        "deepfake model."
    ),
    version="1.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=[],
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)

app.include_router(predict_router)


@app.get("/health", tags=["Health"])
async def health() -> dict[str, str]:
    """Return a simple status payload for monitoring and UI checks."""
    from backend.services.model_service import ModelServiceError
    try:
        load_model()
    except (ModelServiceError, ValueError):
        return {"status": "ok", "inference": "configuration required"}
    return {"status": "ok", "inference": "configured"}


if __name__ == "__main__":
    import uvicorn

    uvicorn.run("backend.main:app", host="127.0.0.1", port=8000)
