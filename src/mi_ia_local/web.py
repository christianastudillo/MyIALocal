"""API y servidor web local con FastAPI para Nathaly."""

from __future__ import annotations

import base64
import json
import os
import secrets
import shutil
import threading
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit

from fastapi import FastAPI, File, HTTPException, Request, UploadFile
from fastapi.responses import HTMLResponse, Response, StreamingResponse
from fastapi.middleware.trustedhost import TrustedHostMiddleware
from .nathaly_auth import install_auth
from pydantic import BaseModel, Field

from .agent import PersonalAssistant
from .config import Settings, default_base_dir
from .extras import (
    backup_database,
    daily_summary,
    load_env_file,
    start_windows_reminders,
)
from .neural_net import add_custom_sample, train_intent_model
from .rag import SUPPORTED_EXTENSIONS, extract_text_from_file, index_file, list_documents
from .tasks import (
    add_task,
    delete_task,
    export_ics,
    list_tasks,
    set_task_done,
    weekly_summary,
)
from .tools import (
    clear_chat_history,
    create_conversation,
    delete_conversation,
    list_conversations,
    search_history,
    delete_note,
    delete_preference,
    get_chat_history,
    get_system_info,
    list_notes,
    list_suggestions,
    save_note,
    save_preference,
    save_suggestion,
)
from .voice import speak_text, transcribe_audio, voice_capabilities


class ChatRequest(BaseModel):
    message: str = Field(..., min_length=1)
    model: str | None = None
    conversation_id: int = 1
    images: list[str] = Field(default_factory=list, max_length=3)
    web: bool = False


class ApprovalDecision(BaseModel):
    approval_id: str = Field(..., min_length=20, max_length=128)
    approve: bool


class StudyRequest(BaseModel):
    filepath: str
    kind: str = Field(pattern="^(resumen|preguntas|tarjetas)$")
    model: str | None = None


class SuggestionRequest(BaseModel):
    kind: str = Field(default="sugerencia", pattern="^(sugerencia|problema)$")
    content: str = Field(..., min_length=3, max_length=2000)


class TaskRequest(BaseModel):
    title: str = Field(..., min_length=1, max_length=200)
    project: str = Field(default="", max_length=60)
    priority: str = Field(default="media", pattern="^(alta|media|baja)$")
    due: str | None = None


class TaskUpdateRequest(BaseModel):
    done: bool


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
    if settings is None:
        load_env_file(default_base_dir() / "data" / "config.env")
    cfg = settings or Settings()
    cfg.ensure_dirs()
    assistant = PersonalAssistant(cfg)
    assistant.sync_documents()

    @asynccontextmanager
    async def lifespan(_: FastAPI):
        # En segundo plano: detectar la GPU y cargar el modelo antes del primer mensaje.
        backup_database(cfg.db_path)
        start_windows_reminders(cfg.db_path)
        threading.Thread(target=get_system_info, args=(cfg,), daemon=True).start()
        threading.Thread(target=assistant.llm.warm_up, daemon=True).start()
        yield

    app = FastAPI(title="Nathaly - IA Local", version="0.5.0", lifespan=lifespan)
    # Solo se aceptan peticiones dirigidas a esta PC (evita ataques de "DNS rebinding").
    extra = os.environ.get("NATHALY_ALLOWED_HOSTS", "")
    allowed = ["127.0.0.1", "localhost", "testserver"]
    allowed += [h.strip() for h in extra.split(",") if h.strip()]
    app.add_middleware(TrustedHostMiddleware, allowed_hosts=allowed)
    password = os.environ.get("NATHALY_PASSWORD", "")

    static_html = Path(__file__).resolve().parent / "static" / "index.html"

    @app.get("/", response_class=HTMLResponse)
    def home() -> str:
        if not static_html.exists():
            raise HTTPException(status_code=404, detail="Interfaz web no encontrada.")
        html = static_html.read_text(encoding="utf-8")
        script = ('<script src="/nathaly-approvals.js" defer></script>'
                  '<script src="/nathaly-audit.js" defer></script>')
        return html.replace("</body>", script + "</body>") if "</body>" in html else html + script

    @app.get("/nathaly-approvals.js")
    def approval_panel_script() -> Response:
        path = Path(__file__).resolve().parent / "static" / "approval_panel.js"
        if not path.is_file():
            raise HTTPException(status_code=404, detail="Panel de seguridad no instalado.")
        return Response(path.read_text(encoding="utf-8"), media_type="text/javascript",
                        headers={"Cache-Control": "no-store", "X-Content-Type-Options": "nosniff"})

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
            return assistant.chat(
                req.message, model=req.model, conversation_id=req.conversation_id,
                images=req.images, web=req.web,
            )
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.post("/api/chat/stream")
    def chat_stream(req: ChatRequest) -> StreamingResponse:
        if not req.message.strip():
            raise HTTPException(status_code=400, detail="El mensaje no puede estar vacío.")
        if sum(map(len, req.images)) > 12 * 1024 * 1024:
            raise HTTPException(status_code=413, detail="Las imágenes pesan demasiado.")

        def event_stream():
            try:
                for event in assistant.chat_stream(
                    req.message, model=req.model, conversation_id=req.conversation_id,
                    images=req.images, web=req.web,
                ):
                    yield json.dumps(event, ensure_ascii=False) + "\n"
            except Exception as exc:
                yield json.dumps({"type": "error", "error": str(exc)}, ensure_ascii=False) + "\n"

        return StreamingResponse(event_stream(), media_type="application/x-ndjson")

    @app.get("/nathaly-audit.js")
    def audit_panel_script() -> Response:
        path = Path(__file__).resolve().parent / "static" / "audit_panel.js"
        if not path.is_file():
            raise HTTPException(status_code=404, detail="Panel de auditoría no instalado.")
        return Response(path.read_text(encoding="utf-8"), media_type="text/javascript",
                        headers={"Cache-Control": "no-store", "X-Content-Type-Options": "nosniff"})

    @app.get("/api/tools/history")
    def tool_operation_history(limit: int = 50) -> dict[str, Any]:
        if not password:
            raise HTTPException(status_code=403, detail="Configura NATHALY_PASSWORD.")
        return {"operations": assistant.list_operation_history(limit)}

    @app.get("/api/tools/pending")
    def pending_tool_approvals() -> dict[str, Any]:
        if not password:
            raise HTTPException(status_code=403, detail="Configura NATHALY_PASSWORD.")
        return {"pending_approvals": assistant.list_pending_approvals()}

    @app.post("/api/tools/approval")
    def decide_tool_approval(req: ApprovalDecision, request: Request) -> dict[str, Any]:
        if request.headers.get("X-Nathaly-Approval") != "1":
            raise HTTPException(status_code=403, detail="Falta encabezado de confirmación.")
        if not password:
            raise HTTPException(status_code=403, detail="Configura NATHALY_PASSWORD para aprobar acciones.")
        result = assistant.decide_tool_approval(req.approval_id, req.approve)
        if result["status"] == "expired_or_unknown":
            raise HTTPException(status_code=404, detail="Autorización desconocida o caducada.")
        return result

    @app.get("/api/history")
    def history(limit: int = 30, conversation_id: int = 1) -> dict[str, Any]:
        return {"messages": get_chat_history(cfg.db_path, limit, conversation_id)}

    @app.delete("/api/history")
    def delete_history(conversation_id: int = 1) -> dict[str, Any]:
        clear_chat_history(cfg.db_path, conversation_id)
        return {"ok": True}

    @app.get("/api/conversations")
    def conversations() -> dict[str, Any]:
        return {"conversations": list_conversations(cfg.db_path)}

    @app.post("/api/conversations")
    def new_conversation() -> dict[str, Any]:
        return {"id": create_conversation(cfg.db_path)}

    @app.delete("/api/conversations/{conversation_id}")
    def remove_conversation(conversation_id: int) -> dict[str, Any]:
        delete_conversation(cfg.db_path, conversation_id)
        return {"ok": True}

    @app.get("/api/search")
    def search(q: str) -> dict[str, Any]:
        return {"results": search_history(cfg.db_path, q) if q.strip() else []}

    @app.get("/api/today")
    def today() -> dict[str, Any]:
        return {"summary": daily_summary(cfg.db_path)}

    @app.post("/api/study")
    def study(req: StudyRequest) -> dict[str, Any]:
        # Solo se leen archivos que ya están indexados.
        if req.filepath not in {d["filepath"] for d in list_documents(cfg.db_path)}:
            raise HTTPException(status_code=404, detail="Documento no encontrado.")
        ask = {
            "resumen": "Resume el documento en los puntos clave.",
            "preguntas": "Crea 8 preguntas de examen sobre el documento y pon las respuestas al final.",
            "tarjetas": "Crea 10 tarjetas de estudio con el formato 'Pregunta: ... / Respuesta: ...'.",
        }[req.kind]
        try:
            text = extract_text_from_file(Path(req.filepath))[:12000]
            reply = assistant.llm.chat(
                [{"role": "user", "content": f"{ask}\n\nDOCUMENTO:\n{text}"}],
                system_prompt="Eres una tutora. Responde en español y usa solo el documento.",
                model=req.model,
            )
        except Exception as exc:
            raise HTTPException(status_code=503, detail=f"No se pudo generar: {exc}") from exc
        return {"text": reply}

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
        file.file.seek(0, os.SEEK_END)
        size = file.file.tell()
        file.file.seek(0)
        if size > cfg.max_upload_mb * 1024 * 1024:
            raise HTTPException(
                status_code=413, detail=f"El archivo supera los {cfg.max_upload_mb} MB."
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

    @app.get("/api/tasks")
    def tasks() -> dict[str, Any]:
        return {"tasks": list_tasks(cfg.db_path), "summary": weekly_summary(cfg.db_path)}

    @app.post("/api/tasks")
    def create_task(req: TaskRequest) -> dict[str, Any]:
        try:
            task, created = add_task(
                cfg.db_path, req.title, req.project, req.priority, req.due
            )
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        return {"task": task, "created": created}

    @app.patch("/api/tasks/{task_id}")
    def update_task(task_id: int, req: TaskUpdateRequest) -> dict[str, Any]:
        if not set_task_done(cfg.db_path, task_id, req.done):
            raise HTTPException(status_code=404, detail="Tarea no encontrada.")
        return {"ok": True}

    @app.delete("/api/tasks/{task_id}")
    def remove_task(task_id: int) -> dict[str, Any]:
        if not delete_task(cfg.db_path, task_id):
            raise HTTPException(status_code=404, detail="Tarea no encontrada.")
        return {"ok": True}

    @app.get("/api/tasks.ics")
    def tasks_calendar() -> Response:
        return Response(
            export_ics(cfg.db_path),
            media_type="text/calendar",
            headers={"Content-Disposition": 'attachment; filename="nathaly-tareas.ics"'},
        )

    @app.get("/api/suggestions")
    def suggestions() -> dict[str, Any]:
        return {"suggestions": list_suggestions(cfg.db_path)}

    @app.post("/api/suggestions")
    def create_suggestion(req: SuggestionRequest) -> dict[str, Any]:
        try:
            save_suggestion(cfg.db_path, req.kind, req.content)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        return {"suggestions": list_suggestions(cfg.db_path)}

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

    install_auth(app)
    return app


app = create_app()
