"""Pruebas automatizadas para Mi IA Local."""

from __future__ import annotations

from pathlib import Path

from fastapi.testclient import TestClient

from mi_ia_local.agent import PersonalAssistant
from mi_ia_local.config import Settings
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
        "chat",
        lambda messages, system_prompt=None, model=None, temperature=0.4: "Respuesta simulada desde Ollama local.",
    )
    monkeypatch.setattr(
        assistant.llm,
        "chat_stream",
        lambda messages, system_prompt=None, model=None, temperature=0.4: iter(["Hola ", "desde ", "Nathaly"]),
    )

    out = assistant.chat("hola como estas")
    assert out["used_ollama"] is True
    assert out["reply_to"] == "hola como estas"
    assert out["reply"] == "Respuesta simulada desde Ollama local."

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
