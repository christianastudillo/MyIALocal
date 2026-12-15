"""Módulo de voz local: síntesis de voz (TTS offline) y transcripción (STT opcional)."""

from __future__ import annotations

import threading
from pathlib import Path
from typing import Any

_TTS_LOCK = threading.Lock()
_STT_LOCK = threading.Lock()
_STT_MODELS: dict[str, Any] = {}


def _select_spanish_voice(engine: Any) -> None:
    try:
        voices = engine.getProperty("voices") or []
        for voice in voices:
            name = (getattr(voice, "name", "") or "").lower()
            langs = " ".join(str(x).lower() for x in (getattr(voice, "languages", []) or []))
            if "spanish" in name or "español" in name or "es_" in langs or "es-" in langs or "sabina" in name or "helena" in name:
                engine.setProperty("voice", voice.id)
                return
    except Exception:
        pass


def speak_text(text: str, rate: int = 185) -> dict[str, Any]:
    """Reproduce texto en voz alta usando la síntesis offline de Windows (pyttsx3)."""
    clean = text.strip()
    if not clean:
        return {"ok": False, "error": "Texto vacío."}
    try:
        import pyttsx3

        with _TTS_LOCK:
            engine = pyttsx3.init()
            _select_spanish_voice(engine)
            engine.setProperty("rate", rate)
            engine.say(clean)
            engine.runAndWait()
            engine.stop()
        return {"ok": True}
    except Exception as exc:
        return {"ok": False, "error": str(exc)}


def transcribe_audio(
    audio_path: Path, model_size: str = "small", language: str = "es"
) -> dict[str, Any]:
    """Transcribe audio local con faster-whisper si está instalado."""
    if not audio_path.exists():
        return {"ok": False, "text": "", "error": "Archivo de audio no encontrado."}
    try:
        from faster_whisper import WhisperModel
    except ImportError:
        return {
            "ok": False,
            "text": "",
            "error": (
                "faster-whisper no está instalado. Instálalo con: "
                "uv pip install faster-whisper"
            ),
        }

    try:
        with _STT_LOCK:
            model = _STT_MODELS.get(model_size)
            if model is None:
                model = _STT_MODELS[model_size] = WhisperModel(
                    model_size, device="cpu", compute_type="int8"
                )
        segments, info = model.transcribe(str(audio_path), language=language)
        text = " ".join(seg.text.strip() for seg in segments).strip()
        return {
            "ok": True,
            "text": text,
            "language": info.language,
            "device": "cpu",
        }
    except Exception as exc:
        return {"ok": False, "text": "", "error": str(exc)}


def voice_capabilities() -> dict[str, Any]:
    """Informa qué capacidades de voz están listas en el entorno."""
    tts_ready = False
    try:
        import pyttsx3  # noqa: F401

        tts_ready = True
    except ImportError:
        pass

    stt_ready = False
    try:
        import faster_whisper  # noqa: F401

        stt_ready = True
    except ImportError:
        pass

    return {
        "tts_offline_ready": tts_ready,
        "stt_whisper_ready": stt_ready,
    }
