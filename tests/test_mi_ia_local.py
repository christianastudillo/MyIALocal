"""Pruebas automatizadas para Mi IA Local."""

from __future__ import annotations

import json
import zipfile
from datetime import datetime
from pathlib import Path

import httpx

from fastapi.testclient import TestClient

from mi_ia_local.agent import PersonalAssistant
from mi_ia_local.config import Settings
from mi_ia_local.dates import parse_when
from mi_ia_local.extras import backup_database, extract_office_text, parse_ics
from mi_ia_local.llm import OllamaClient
from mi_ia_local.toolbox import run_tool
from mi_ia_local.neural_net import IntentClassifier, add_custom_sample, train_intent_model
from mi_ia_local.rag import index_directory, search_documents
from mi_ia_local.tools import delete_note, list_notes, save_note, search_notes
from mi_ia_local.web import create_app


def _make_settings(tmp_path: Path) -> Settings:
    cfg = Settings(base_dir=tmp_path)
    cfg.ensure_dirs()
    return cfg


def test_neural_network_trains_and_predicts(tmp_path: Path) -> None:
    cfg = _make_settings(tmp_path)
    samples_path = cfg.models_dir / "intent_samples.json"
    add_custom_sample(samples_path, "abre mis archivos pdf de facturas", "buscar_documentos")

    metrics = train_intent_model(
        checkpoint_path=cfg.nn_checkpoint_path,
        samples_path=samples_path,
        epochs=90,
    )
    assert metrics.train_accuracy >= 0.85
    assert cfg.nn_checkpoint_path.exists()

    clf = IntentClassifier(cfg.nn_checkpoint_path, samples_path=samples_path)
    pred = clf.predict("busca en mis documentos sobre facturas")
    assert pred["intent"] == "buscar_documentos"
    assert pred["confidence"] > 0.4


def test_rag_indexes_and_searches_documents(tmp_path: Path) -> None:
    cfg = _make_settings(tmp_path)
    doc1 = cfg.docs_dir / "proyecto_robotica.md"
    doc1.write_text(
        "El brazo robotico usa servomotores MG996R y una placa Arduino Mega.",
        encoding="utf-8",
    )
    doc2 = cfg.docs_dir / "recetas.txt"
    doc2.write_text(
        "Para hacer cafe espresso usa agua a 92 grados centigrados.",
        encoding="utf-8",
    )

    results = index_directory(cfg.docs_dir, cfg.db_path)
    assert len(results) == 2
    assert all(r["status"] == "indexed" for r in results)

    hits = search_documents("que servomotores usa el brazo robotico", cfg.db_path)
    assert hits
    assert hits[0].filename == "proyecto_robotica.md"
    assert "MG996R" in hits[0].text


def test_notes_crud(tmp_path: Path) -> None:
    cfg = _make_settings(tmp_path)
    n1 = save_note(cfg.db_path, "Comprar teclado mecanico")
    save_note(cfg.db_path, "Revisar GPU RTX 5060")

    all_notes = list_notes(cfg.db_path)
    assert len(all_notes) == 2

    found = search_notes(cfg.db_path, "teclado")
    assert len(found) == 1
    assert found[0]["id"] == n1["id"]

    assert delete_note(cfg.db_path, n1["id"]) is True
    assert len(list_notes(cfg.db_path)) == 1


def test_assistant_saves_note_and_uses_rag_offline(tmp_path: Path) -> None:
    cfg = _make_settings(tmp_path)
    (cfg.docs_dir / "manual.md").write_text(
        "La contraseña del laboratorio local es AlfaBeta99.",
        encoding="utf-8",
    )
    assistant = PersonalAssistant(cfg)
    assistant.sync_documents()

    res_note = assistant.chat("guarda una nota: estudiar redes neuronales el lunes")
    assert "Nota guardada" in " ".join(res_note["tools"])
    assert any("estudiar redes neuronales" in n["content"] for n in list_notes(cfg.db_path))

    res_doc = assistant.chat("busca en mis documentos la contraseña del laboratorio")
    assert res_doc["sources"]
    assert res_doc["sources"][0]["filename"] == "manual.md"


def test_assistant_uses_ollama_when_mocked(tmp_path: Path, monkeypatch) -> None:
    cfg = _make_settings(tmp_path)
    assistant = PersonalAssistant(cfg)

    monkeypatch.setattr(
        assistant.llm,
        "status",
        lambda use_cache=False: {
            "available": True,
            "url": cfg.ollama_url,
            "models": ["qwen2.5:7b"],
            "configured_model": "qwen2.5:7b",
            "has_configured_model": True,
            "embed_model": "nomic-embed-text",
            "has_embed_model": False,
            "error": None,
        },
    )
    monkeypatch.setattr(
        assistant.llm,
        "chat_with_tools",
        lambda messages, system_prompt, model, tools, execute: iter(["Hola ", "desde ", "Nathaly"]),
    )

    out = assistant.chat("hola como estas")
    assert out["used_ollama"] is True
    assert out["reply_to"] == "hola como estas"
    assert out["reply"] == "Hola desde Nathaly"

    events = list(assistant.chat_stream("prueba stream"))
    assert events[0]["type"] == "meta"
    assert events[0]["reply_to"] == "prueba stream"
    assert events[-1]["type"] == "done"
    assert events[-1]["reply"] == "Hola desde Nathaly"


def test_fastapi_endpoints(tmp_path: Path) -> None:
    cfg = _make_settings(tmp_path)
    app = create_app(cfg)
    client = TestClient(app)

    home_resp = client.get("/")
    assert home_resp.status_code == 200
    assert "Nathaly" in home_resp.text
    assert "neural-3d-canvas" in home_resp.text

    status_resp = client.get("/api/status")
    assert status_resp.status_code == 200
    assert status_resp.json()["name"] == "Nathaly"
    assert "system" in status_resp.json()

    stream_resp = client.post("/api/chat/stream", json={"message": "que gpu tengo"})
    assert stream_resp.status_code == 200
    assert '"type": "done"' in stream_resp.text

    note_resp = client.post("/api/notes", json={"content": "Probar API local"})
    assert note_resp.status_code == 200

    nn_resp = client.post("/api/nn/predict", json={"text": "que gpu tengo"})
    assert nn_resp.status_code == 200
    assert "intent" in nn_resp.json()

    pref_resp = client.post(
        "/api/learning/preferences",
        json={"content": "Prefiero respuestas cortas con comandos"},
    )
    assert pref_resp.status_code == 200
    pref_id = pref_resp.json()["preference"]["id"]

    fb_resp = client.post(
        "/api/learning/feedback",
        json={
            "user_message": "dame el enlace de descarga a minikube",
            "assistant_reply": "Aquí tienes el enlace oficial...",
            "predicted_intent": "buscar_documentos",
            "target_intent": "chat_general",
            "rating": -1,
            "preference_note": "Incluye enlaces oficiales",
        },
    )
    assert fb_resp.status_code == 200
    assert fb_resp.json()["learning"]["stats"]["corrected_feedback"] == 1

    learn_resp = client.get("/api/learning")
    assert learn_resp.status_code == 200
    assert learn_resp.json()["stats"]["preferences_count"] >= 2

    assert client.delete(f"/api/learning/preferences/{pref_id}").status_code == 200


def test_auto_preference_detection(tmp_path: Path) -> None:
    cfg = _make_settings(tmp_path)
    assistant = PersonalAssistant(cfg)
    out = assistant.chat("prefiero respuestas breves y tecnicas")
    assert "Preferencia aprendida" in out["tools"]
    prefs = assistant.learning_summary()["preferences"]
    assert any("respuestas breves" in p["content"] for p in prefs)


def test_search_refreshes_after_document_changes(tmp_path: Path) -> None:
    cfg = _make_settings(tmp_path)
    doc = cfg.docs_dir / "nota.md"
    doc.write_text("El servidor usa el puerto naranja.", encoding="utf-8")
    index_directory(cfg.docs_dir, cfg.db_path)
    assert search_documents("puerto naranja", cfg.db_path)

    doc.write_text("El servidor usa el puerto violeta.", encoding="utf-8")
    index_directory(cfg.docs_dir, cfg.db_path)
    assert "violeta" in search_documents("puerto", cfg.db_path)[0].text
    assert not search_documents("de la que en", cfg.db_path)


def test_suggestions_upload_limit_and_host_check(tmp_path: Path) -> None:
    cfg = _make_settings(tmp_path)
    cfg.max_upload_mb = 1
    client = TestClient(create_app(cfg))

    resp = client.post("/api/suggestions", json={"kind": "problema", "content": "No carga"})
    assert resp.status_code == 200
    assert resp.json()["suggestions"][0]["content"] == "No carga"

    big = b"a" * (1024 * 1024 + 1)
    up = client.post("/api/documents/upload", files={"file": ("grande.txt", big)})
    assert up.status_code == 413

    assert client.get("/", headers={"host": "sitio-malo.com"}).status_code == 400


def test_tasks_priority_dedupe_summary_and_calendar(tmp_path: Path) -> None:
    cfg = _make_settings(tmp_path)
    client = TestClient(create_app(cfg))
    first = client.post("/api/tasks", json={"title": "Entregar informe", "due": "2020-01-01T10:00"})
    assert first.json()["created"] is True
    again = client.post("/api/tasks", json={"title": "entregar  informe", "priority": "alta"})
    assert again.json()["created"] is False
    assert again.json()["task"]["due"] == "2020-01-01T10:00"

    data = client.get("/api/tasks").json()
    assert len(data["tasks"]) == 1
    assert "Atrasadas" in data["summary"]
    assert "SUMMARY:Entregar informe" in client.get("/api/tasks.ics").text
    assert client.post("/api/tasks", json={"title": "x", "due": "mañana"}).status_code == 400

    task_id = data["tasks"][0]["id"]
    assert client.patch(f"/api/tasks/{task_id}", json={"done": True}).status_code == 200
    assert "BEGIN:VEVENT" not in client.get("/api/tasks.ics").text
    assert client.delete(f"/api/tasks/{task_id}").status_code == 200


def test_chat_creates_task(tmp_path: Path) -> None:
    cfg = _make_settings(tmp_path)
    client = TestClient(create_app(cfg))
    client.post("/api/chat", json={"message": "agrega tarea urgente: estudiar redes"})
    client.post("/api/chat", json={"message": "la tarea de ayer fue difícil"})
    tasks = client.get("/api/tasks").json()["tasks"]
    assert [(t["title"], t["priority"]) for t in tasks] == [("estudiar redes", "alta")]


def test_spanish_dates() -> None:
    now = datetime(2026, 12, 14, 22, 0)  # lunes
    cases = {
        "entregar informe el viernes a las 10": ("entregar informe", "2026-12-18T10:00"),
        "llamar a Ana mañana a las 3 de la tarde": ("llamar a Ana", "2026-12-15T15:00"),
        "revisar correo en 2 horas": ("revisar correo", "2026-12-15T00:00"),
        "examen el 5 de enero": ("examen", "2027-01-05T09:00"),
        "leer la mañana del libro": ("leer la mañana del libro", None),
        "pago el 31/02": ("pago el 31/02", None),
    }
    for text, expected in cases.items():
        assert parse_when(text, now) == expected, text


def test_model_tools_conversations_and_reminder(tmp_path: Path) -> None:
    cfg = _make_settings(tmp_path)
    client = TestClient(create_app(cfg))
    result, label = run_tool("crear_tarea", {"titulo": "estudiar", "fecha": "mañana a las 8"}, cfg.db_path, False)
    assert "Tarea guardada" in label and "T08:00" in result
    assert run_tool("buscar_web", {"consulta": "x"}, cfg.db_path, False)[1] == ""

    new_id = client.post("/api/conversations").json()["id"]
    client.post("/api/chat", json={"message": "recuérdame pagar internet el viernes", "conversation_id": new_id})
    assert any(t["title"] == "pagar internet" for t in client.get("/api/tasks").json()["tasks"])
    assert client.get("/api/history", params={"conversation_id": new_id}).json()["messages"]
    assert not client.get("/api/history").json()["messages"]
    assert client.get("/api/search", params={"q": "internet"}).json()["results"][0]["id"] == new_id
    client.delete(f"/api/conversations/{new_id}")
    assert not client.get("/api/search", params={"q": "internet"}).json()["results"]


def test_ollama_tool_loop(monkeypatch) -> None:
    seen: list[dict] = []

    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content)
        seen.append(body)
        if len(seen) == 1:
            message = {"content": "", "tool_calls": [{"function": {"name": "listar_tareas", "arguments": {}}}]}
        else:
            message = {"content": "No tienes pendientes."}
        return httpx.Response(200, text=json.dumps({"message": message, "done": True}))

    real = httpx.Client
    monkeypatch.setattr(httpx, "Client", lambda **kw: real(transport=httpx.MockTransport(handler), **kw))
    out = OllamaClient().chat_with_tools(
        [{"role": "user", "content": "?"}], "s", "qwen2.5:7b", [{"type": "function"}], lambda n, a: "nada"
    )
    assert "".join(out) == "No tienes pendientes."
    assert seen[1]["messages"][-1] == {"role": "tool", "tool_name": "listar_tareas", "content": "nada"}


def test_office_backup_calendar_and_password(tmp_path: Path, monkeypatch) -> None:
    cfg = _make_settings(tmp_path)
    docx = cfg.docs_dir / "a.docx"
    with zipfile.ZipFile(docx, "w") as z:
        z.writestr("word/document.xml", '<w:document xmlns:w="x"><w:p><w:r><w:t>Hola Word</w:t></w:r></w:p></w:document>')
    assert extract_office_text(docx) == "Hola Word"
    (cfg.docs_dir / "roto.docx").write_bytes(b"no es un zip")
    assert {r["status"] for r in index_directory(cfg.docs_dir, cfg.db_path)} == {"indexed", "error"}

    save_note(cfg.db_path, "x")
    assert backup_database(cfg.db_path).exists()
    ics = "BEGIN:VEVENT\r\nDTSTART;VALUE=DATE:20261215\r\nSUMMARY:Examen\r\nEND:VEVENT"
    assert parse_ics(ics) == [(datetime(2026, 12, 15), "Examen")]

    monkeypatch.setenv("NATHALY_PASSWORD", "clave-segura")
    client = TestClient(create_app(cfg))
    assert client.get("/api/today").status_code == 401
    assert client.get("/api/today", auth=("yo", "clave-segura")).status_code == 200
    bad = client.post("/api/conversations", auth=("yo", "clave-segura"), headers={"origin": "http://otro.com"})
    assert bad.status_code == 403
