"""API y servidor web local con FastAPI para Nathaly."""

from __future__ import annotations

import json
import shutil
from pathlib import Path
from typing import Any

from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.responses import HTMLResponse, StreamingResponse
from pydantic import BaseModel, Field

from .agent import PersonalAssistant
from .config import Settings
from .neural_net import add_custom_sample, train_intent_model
from .rag import SUPPORTED_EXTENSIONS, index_file, list_documents
from .tools import (
    clear_chat_history,
    delete_note,
    delete_preference,
    get_chat_history,
    get_system_info,
    list_notes,
    save_note,
    save_preference,
)
from .voice import speak_text, transcribe_audio, voice_capabilities


class ChatRequest(BaseModel):
    message: str = Field(..., min_length=1)
    model: str | None = None


class NoteRequest(BaseModel):
    content: str = Field(..., min_length=1)


class PreferenceRequest(BaseModel):
    content: str = Field(..., min_length=2)


class FeedbackRequest(BaseModel):
    user_message: str = Field(..., min_length=1)
    assistant_reply: str = ""
    predicted_intent: str = "chat_general"
    target_intent: str | None = None
    rating: int = Field(default=1, ge=-1, le=1)
    preference_note: str | None = None


class TrainRequest(BaseModel):
    epochs: int = Field(default=120, ge=10, le=1000)
    lr: float = Field(default=0.015, gt=0.0001, le=0.5)
    hidden_dim: int = Field(default=64, ge=16, le=512)


class SampleRequest(BaseModel):
    text: str = Field(..., min_length=2)
    label: str = Field(..., min_length=2)


class PredictRequest(BaseModel):
    text: str = Field(..., min_length=1)


class SpeakRequest(BaseModel):
    text: str = Field(..., min_length=1)


def create_app(settings: Settings | None = None) -> FastAPI:
    cfg = settings or Settings()
    cfg.ensure_dirs()
    assistant = PersonalAssistant(cfg)
    assistant.sync_documents()

    app = FastAPI(title="Nathaly - IA Local", version="0.4.0")
    static_html = Path(__file__).resolve().parent / "static" / "index.html"

    @app.get("/", response_class=HTMLResponse)
    def home() -> str:
        if not static_html.exists():
            raise HTTPException(status_code=404, detail="Interfaz web no encontrada.")
        return static_html.read_text(encoding="utf-8")

    @app.get("/api/status")
    def status() -> dict[str, Any]:
        return {
            "name": "Nathaly",
            "system": get_system_info(cfg),
            "ollama": assistant.llm.status(use_cache=True),
            "neural_net": assistant.classifier.info(),
            "voice": voice_capabilities(),
            "documents_count": len(list_documents(cfg.db_path)),
            "notes_count": len(list_notes(cfg.db_path, limit=1000)),
        }

    @app.post("/api/chat")
    def chat(req: ChatRequest) -> dict[str, Any]:
        try:
            return assistant.chat(req.message, model=req.model)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.post("/api/chat/stream")
    def chat_stream(req: ChatRequest) -> StreamingResponse:
        if not req.message.strip():
            raise HTTPException(status_code=400, detail="El mensaje no puede estar vacío.")

        def event_stream():
            try:
                for event in assistant.chat_stream(req.message, model=req.model):
                    yield json.dumps(event, ensure_ascii=False) + "\n"
            except Exception as exc:
                yield json.dumps({"type": "error", "error": str(exc)}, ensure_ascii=False) + "\n"

        return StreamingResponse(event_stream(), media_type="application/x-ndjson")

    @app.get("/api/history")
    def history(limit: int = 30) -> dict[str, Any]:
        return {"messages": get_chat_history(cfg.db_path, limit=limit)}

    @app.delete("/api/history")
    def delete_history() -> dict[str, Any]:
        clear_chat_history(cfg.db_path)
        return {"ok": True}

    @app.get("/api/learning")
    def get_learning() -> dict[str, Any]:
        return assistant.learning_summary()

    @app.post("/api/learning/feedback")
    def post_feedback(req: FeedbackRequest) -> dict[str, Any]:
        return assistant.learn_from_feedback(
            user_message=req.user_message,
            assistant_reply=req.assistant_reply,
            predicted_intent=req.predicted_intent,
            rating=req.rating,
            target_intent=req.target_intent,
            preference_note=req.preference_note,
        )

    @app.post("/api/learning/preferences")
    def post_preference(req: PreferenceRequest) -> dict[str, Any]:
        try:
            pref = save_preference(cfg.db_path, req.content, source="manual")
            return {"preference": pref, "learning": assistant.learning_summary()}
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.delete("/api/learning/preferences/{pref_id}")
    def remove_preference(pref_id: int) -> dict[str, Any]:
        deleted = delete_preference(cfg.db_path, pref_id)
        if not deleted:
            raise HTTPException(status_code=404, detail="Preferencia no encontrada.")
        return {"ok": True, "learning": assistant.learning_summary()}

    @app.post("/api/learning/retrain")
    def retrain_learning() -> dict[str, Any]:
        metrics = assistant.retrain_from_usage(epochs=120)
        return {"metrics": metrics, "learning": assistant.learning_summary()}

    @app.get("/api/documents")
    def documents() -> dict[str, Any]:
        return {"documents": list_documents(cfg.db_path)}

    @app.post("/api/documents/sync")
    def sync_docs() -> dict[str, Any]:
        results = assistant.sync_documents()
        return {"results": results, "documents": list_documents(cfg.db_path)}

    @app.post("/api/documents/upload")
    async def upload_doc(file: UploadFile = File(...)) -> dict[str, Any]:
        if not file.filename:
            raise HTTPException(status_code=400, detail="Archivo sin nombre.")
        safe_name = Path(file.filename).name
        ext = Path(safe_name).suffix.lower()
        if ext not in SUPPORTED_EXTENSIONS:
            raise HTTPException(
                status_code=400,
                detail=f"Extensión no soportada ({ext}). Usa: {sorted(SUPPORTED_EXTENSIONS)}",
            )
        dest = cfg.docs_dir / safe_name
        with dest.open("wb") as f:
            shutil.copyfileobj(file.file, f)
        result = index_file(dest, cfg.db_path, embed_fn=assistant._embed_if_ready())
        return {"indexed": result, "documents": list_documents(cfg.db_path)}

    @app.get("/api/notes")
    def notes() -> dict[str, Any]:
        return {"notes": list_notes(cfg.db_path)}

    @app.post("/api/notes")
    def create_note(req: NoteRequest) -> dict[str, Any]:
        try:
            note = save_note(cfg.db_path, req.content)
            return {"note": note}
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.delete("/api/notes/{note_id}")
    def remove_note(note_id: int) -> dict[str, Any]:
        deleted = delete_note(cfg.db_path, note_id)
        if not deleted:
            raise HTTPException(status_code=404, detail="Nota no encontrada.")
        return {"ok": True}

    @app.get("/api/nn/info")
    def nn_info() -> dict[str, Any]:
        return assistant.classifier.info()

    @app.post("/api/nn/predict")
    def nn_predict(req: PredictRequest) -> dict[str, Any]:
        return assistant.classifier.predict(req.text)

    @app.post("/api/nn/samples")
    def nn_add_sample(req: SampleRequest) -> dict[str, Any]:
        items = add_custom_sample(assistant.samples_path, req.text, req.label)
        return {"custom_samples_count": len(items)}

    @app.post("/api/nn/train")
    def nn_train(req: TrainRequest) -> dict[str, Any]:
        metrics = train_intent_model(
            checkpoint_path=cfg.nn_checkpoint_path,
            samples_path=assistant.samples_path,
            epochs=req.epochs,
            lr=req.lr,
            hidden_dim=req.hidden_dim,
        )
        assistant.classifier.reload()
        return metrics.to_dict()

    @app.post("/api/voice/speak")
    def voice_speak(req: SpeakRequest) -> dict[str, Any]:
        return speak_text(req.text)

    @app.post("/api/voice/transcribe")
    async def voice_transcribe(file: UploadFile = File(...)) -> dict[str, Any]:
        if not file.filename:
            raise HTTPException(status_code=400, detail="Audio sin nombre.")
        tmp_path = cfg.data_dir / f"tmp_{Path(file.filename).name}"
        with tmp_path.open("wb") as f:
            shutil.copyfileobj(file.file, f)
        try:
            return transcribe_audio(tmp_path)
        finally:
            tmp_path.unlink(missing_ok=True)

    return app


app = create_app()
