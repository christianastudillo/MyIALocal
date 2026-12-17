"""Coordinador principal de Nathaly, con aprendizaje continuo a tu forma de uso."""

from __future__ import annotations

import json
import secrets
import time
import re
import threading
from collections.abc import Iterator
from typing import Any

from .operation_ledger import OperationLedger
from .config import Settings
from .dates import parse_when
from .llm import OllamaClient
from .neural_net import (
    IntentClassifier,
    add_custom_sample,
    normalize_text,
    train_intent_model,
)
from .rag import index_directory, list_documents, search_documents
from .tasks import add_task, weekly_summary
from .toolbox import run_tool, tool_specs, ToolPermissions
from .tools import (
    get_chat_history,
    get_system_info,
    learning_stats,
    list_notes,
    list_preferences,
    save_chat_message,
    save_feedback,
    save_note,
    save_preference,
    search_notes,
)

_SAVE_NOTE_PREFIX = re.compile(
    r"^(?:guarda(?:me)?\s+(?:una\s+)?nota(?:\s+que\s+diga)?|anota(?:\s+que)?|apunta(?:\s+que)?|recuerdame(?:\s+que)?)\s*[:\-]?\s*(.+)$",
    re.IGNORECASE,
)

_AUTO_PREFERENCE_RE = re.compile(
    r"(?:\b(?:prefiero|me gusta que|siempre respondeme|resp[oó]ndeme siempre|h[aá]blame|expl[ií]came siempre|recuerda que (?:yo|prefiero|uso|trabajo)|me llamo|soy)\b.+)",
    re.IGNORECASE,
)

_ADD_TASK_RE = re.compile(
    r"^(?:(?:agrega|a[ñn]ade|crea)(?:me)?\s+(?:una\s+)?tarea(?P<u1>\s+urgente)?(?:\s*[:\-])?"
    r"|(?:nueva\s+)?tarea(?P<u2>\s+urgente)?\s*[:\-])\s+(?P<title>.+)$",
    re.IGNORECASE,
)

_ASKS_TASKS_RE = re.compile(r"\b(tareas?|pendientes?|agenda|calendario|proyectos?|urgentes?)\b")

VALID_INTENTS = {
    "buscar_documentos",
    "nota_personal",
    "herramienta_pc",
    "chat_general",
}


class PersonalAssistant:
    """Integra red neuronal adaptable, RAG, herramientas locales y LLM Ollama para Nathaly."""

    def __init__(self, settings: Settings | None = None) -> None:
        self.settings = settings or Settings()
        self.settings.ensure_dirs()
        self.samples_path = self.settings.models_dir / "intent_samples.json"
        self.classifier = IntentClassifier(
            checkpoint_path=self.settings.nn_checkpoint_path,
            samples_path=self.samples_path,
        )
        self.llm = OllamaClient(
            base_url=self.settings.ollama_url,
            model=self.settings.ollama_model,
            embed_model=self.settings.ollama_embed_model,
            num_ctx=self.settings.num_ctx,
        )
        self._state_lock = threading.Lock()
        self._approval_lock = threading.Lock()
        self._pending_actions: dict[str, dict[str, Any]] = {}
        self.operation_ledger = OperationLedger(self.settings.db_path)

    def _embed_if_ready(self, ollama_status: dict[str, Any] | None = None) -> Any | None:
        status = ollama_status or self.llm.status(use_cache=True)
        if status["available"] and status["has_embed_model"]:
            return self.llm.embed
        return None

    def sync_documents(self) -> list[dict[str, Any]]:
        return index_directory(
            self.settings.docs_dir,
            self.settings.db_path,
            embed_fn=self._embed_if_ready(),
        )

    def _maybe_learn_preference(self, message: str) -> str | None:
        """Detecta automáticamente preferencias de estilo o contexto personal del usuario."""
        clean = message.strip()
        if len(clean) < 8 or len(clean) > 220:
            return None
        if _AUTO_PREFERENCE_RE.search(clean) and "?" not in clean:
            saved = save_preference(self.settings.db_path, clean, source="auto")
            return saved["content"]
        return None

    def _maybe_run_tools(self, message: str, intent: str) -> dict[str, Any]:
        tool_events: list[str] = []
        extra_context: list[str] = []

        norm = normalize_text(message)
        if _ASKS_TASKS_RE.search(norm):
            extra_context.append(
                "Tareas del usuario (fecha actual "
                f"{get_system_info(self.settings)['datetime']}):\n"
                f"{weekly_summary(self.settings.db_path)}"
            )

        if intent == "nota_personal" or "nota" in norm or "recordatorio" in norm:
            notes = search_notes(self.settings.db_path, message, limit=6)
            if not notes:
                notes = list_notes(self.settings.db_path, limit=6)
            if notes:
                formatted_notes = "\n".join(
                    f"- [#{n['id']}] {n['content']} ({n['created_at']})"
                    for n in notes
                )
                extra_context.append(f"Notas personales guardadas:\n{formatted_notes}")
                tool_events.append(f"Consultadas {len(notes)} notas")

        if intent == "herramienta_pc" or any(
            w in norm for w in ("gpu", "vram", "ram", "cpu", "disco", "hora", "sistema", "ollama")
        ):
            sys_info = get_system_info(self.settings)
            ollama_status = self.llm.status(use_cache=True)
            docs = list_documents(self.settings.db_path)
            extra_context.append(
                "Estado del equipo:\n"
                f"- Fecha/Hora: {sys_info['datetime']}\n"
                f"- Sistema: {sys_info['os']} | Python {sys_info['python']}\n"
                f"- CPU hilos: {sys_info['cpu_cores']} | Disco libre: {sys_info['disk_free_gb']} GB\n"
                f"- PyTorch {sys_info['pytorch_version']} | CUDA: {sys_info['cuda_available']} | GPU: {sys_info['gpu_name']}\n"
                f"- Documentos indexados: {len(docs)}\n"
                f"- Ollama activo: {ollama_status['available']} | Modelos: {ollama_status['models']}"
            )
            tool_events.append("Inspección local del equipo")

        return {
            "tool_events": tool_events,
            "extra_context": extra_context,
        }

    def _offline_write_actions(self, message: str, intent: str) -> dict[str, Any]:
        """Fallback local solo cuando Ollama no está disponible."""
        tool_events: list[str] = []
        extra_context: list[str] = []
        norm = normalize_text(message)
        task_match = _ADD_TASK_RE.match(message.strip())
        title, due, urgent = "", None, False
        if task_match:
            urgent = bool(task_match["u1"] or task_match["u2"])
            title, due = parse_when(task_match["title"])
        elif remind := re.match(r"^recu[eé]rdame\s+(.+)$", message.strip(), re.IGNORECASE):
            title, due = parse_when(remind[1])
            if not due:
                title = ""  # sin fecha se guarda como nota, igual que antes
        if title:
            task, created = add_task(
                self.settings.db_path,
                title,
                priority="alta" if urgent else "media",
                due=due,
            )
            label = "Tarea guardada" if created else "Tarea ya existente"
            tool_events.append(f"{label} (#{task['id']})")
            extra_context.append(f"{label}: {task['title']}")
        save_match = _SAVE_NOTE_PREFIX.match(norm)
        if not title and (save_match or (
            intent == "nota_personal"
            and any(w in norm for w in ("guarda", "anota", "apunta", "recuerdame"))
            and not any(w in norm for w in ("cuales", "lista", "muestra", "tengo", "busca"))
        )):
            raw_match = re.match(
                r"^(?:gu[aá]rda(?:me)?\s+(?:una\s+)?nota(?:\s+que\s+diga)?|anota(?:\s+que)?|apunta(?:\s+que)?|recu[eé]rdame(?:\s+que)?)\s*[:\-]?\s*(.+)$",
                message.strip(),
                re.IGNORECASE,
            )
            note_text = raw_match.group(1).strip() if raw_match else message.strip()
            saved = save_note(self.settings.db_path, note_text)
            tool_events.append(f"Nota guardada (#{saved['id']})")
            extra_context.append(f"Nota recién guardada: {saved['content']}")

        return {"tool_events": tool_events, "extra_context": extra_context}

    def request_tool_approval(self, name: str, args: dict[str, Any], *, web: bool = False) -> dict[str, Any]:
        """Valida y guarda una propuesta persistente sin ejecutarla."""
        from .toolbox import _validate
        validated = _validate(name, args)
        return self.operation_ledger.propose(name, validated)

    def list_pending_approvals(self) -> list[dict[str, Any]]:
        return self.operation_ledger.pending()

    def list_operation_history(self, limit: int = 50) -> list[dict[str, Any]]:
        return self.operation_ledger.history(limit)

    def decide_tool_approval(self, approval_id: str, approve: bool) -> dict[str, Any]:
        claim = self.operation_ledger.decide(approval_id, approve)
        if claim['status'] != 'claimed':
            if claim.get('already_processed'):
                return {'status': 'already_processed', 'previous_status': claim['status'],
                        'result': 'Esta autorización ya fue procesada; no se ejecutó de nuevo.'}
            return claim
        try:
            with self._state_lock:
                result, label = run_tool(claim['tool'], claim['arguments'], self.settings.db_path,
                                         False, permissions=ToolPermissions(allow_writes=True, allow_web=False))
        except Exception as exc:
            # No reintentar automáticamente: la escritura podría haberse completado.
            self.operation_ledger.finish(approval_id, 'Resultado incierto: revisar manualmente', '', failed=True)
            return {'status': 'failed', 'result': 'Resultado incierto; revisa las tareas o notas antes de volver a intentar.'}
        self.operation_ledger.finish(approval_id, result, label, failed=not bool(label))
        return {'status': 'completed' if label else 'failed', 'result': result,
                'tool': claim['tool'], 'label': label}

    def _prepare_turn(
        self,
        user_message: str,
        model: str | None = None,
        conversation_id: int = 1,
        images: list[str] | None = None,
    ) -> dict[str, Any]:
        clean_msg = user_message.strip()
        if not clean_msg:
            raise ValueError("El mensaje no puede estar vacío.")

        with self._state_lock:
            prediction = self.classifier.predict(clean_msg)
            intent = prediction["intent"]
            learned_pref = self._maybe_learn_preference(clean_msg)
            tools_out = self._maybe_run_tools(clean_msg, intent)
            if learned_pref:
                tools_out["tool_events"].append("Preferencia aprendida")
                tools_out["extra_context"].append(f"Nueva preferencia guardada del usuario: {learned_pref}")
            prefs = list_preferences(self.settings.db_path, limit=12)
            history = get_chat_history(
                self.settings.db_path,
                limit=self.settings.history_limit,
                conversation_id=conversation_id,
            )

        ollama_status = self.llm.status(use_cache=True)
        embed_fn = (
            self._embed_if_ready(ollama_status)
            if intent == "buscar_documentos"
            else None
        )
        hits = search_documents(
            clean_msg,
            self.settings.db_path,
            top_k=4,
            embed_fn=embed_fn,
        )

        context_blocks: list[str] = list(tools_out["extra_context"])
        if prefs:
            pref_lines = "\n".join(f"- {p['content']}" for p in prefs)
            context_blocks.append(
                f"Preferencias y forma de uso aprendidas del usuario:\n{pref_lines}"
            )
        if hits:
            doc_lines = "\n".join(
                f"[{h.filename} | frag #{h.chunk_index}]: {h.text}" for h in hits
            )
            context_blocks.append(f"Fragmentos de documentos locales:\n{doc_lines}")

        system_prompt = (
            "Eres Nathaly, una asistente personal privada que corre localmente en la PC del usuario. "
            "Responde en español, adaptándote siempre a las preferencias aprendidas del usuario. "
            "Si tienes fragmentos de documentos o notas en el contexto, úsalos y cita el nombre del archivo. "
            "Sé directa y breve: ve al grano, sin saludos repetidos, avisos ni disculpas innecesarias. "
            "Nunca inventes datos del equipo ni contenidos de archivos que no estén en el contexto.\n\n"
            f"Intención detectada por tu red neuronal: {intent} "
            f"(confianza {prediction['confidence']:.0%})."
        )
        if context_blocks:
            system_prompt += "\n\nCONTEXTO LOCAL DISPONIBLE:\n" + "\n\n".join(context_blocks)

        messages = [
            {"role": h["role"], "content": h["content"]}
            for h in history
            if h["role"] in {"user", "assistant"}
        ]
        messages.append({"role": "user", "content": clean_msg})

        target_model = model or self.settings.ollama_model
        can_use_ollama = bool(
            ollama_status["available"]
            and (
                model is not None
                or ollama_status["has_configured_model"]
                or ollama_status["models"]
            )
        )
        if (
            can_use_ollama
            and model is None
            and not ollama_status["has_configured_model"]
            and ollama_status["models"]
        ):
            target_model = ollama_status["models"][0]

        if images and can_use_ollama:
            vision = [
                m for m in ollama_status["models"]
                if any(k in m for k in ("vl", "llava", "vision", "gemma3"))
            ]
            if target_model not in vision:
                if not vision:
                    raise ValueError(
                        "Para ver imágenes instala un modelo de visión: ollama pull qwen2.5vl:7b"
                    )
                target_model = vision[0]
            messages[-1]["images"] = images

        return {
            "conversation_id": conversation_id,
            "clean_msg": clean_msg,
            "prediction": prediction,
            "intent": intent,
            "tools_out": tools_out,
            "hits": hits,
            "system_prompt": system_prompt,
            "messages": messages,
            "target_model": target_model,
            "can_use_ollama": can_use_ollama,
        }

    def chat(self, user_message: str, model: str | None = None, **options: Any) -> dict[str, Any]:
        """Respuesta completa (sin streaming), reutilizando el flujo de chat_stream."""
        done: dict[str, Any] = {}
        for event in self.chat_stream(user_message, model=model, **options):
            if event["type"] == "done":
                done = event
        done.pop("type", None)
        return done

    def chat_stream(
        self,
        user_message: str,
        model: str | None = None,
        conversation_id: int = 1,
        images: list[str] | None = None,
        web: bool = False,
    ) -> Iterator[dict[str, Any]]:
        """Genera eventos en streaming (meta -> tokens -> done) sin bloquear el servidor."""
        ctx = self._prepare_turn(user_message, model, conversation_id, images)
        events: list[str] = ctx["tools_out"]["tool_events"]
        sources = [h.to_dict() for h in ctx["hits"]]

        def payload(kind: str, used: bool) -> dict[str, Any]:
            return {
                "type": kind,
                "reply_to": ctx["clean_msg"],
                "intent": ctx["prediction"],
                "tools": list(events),
                "sources": sources,
                "used_ollama": used,
                "model": ctx["target_model"] if used else "solo-motor-local",
            }

        yield payload("meta", ctx["can_use_ollama"])

        already_saved = any("guardada" in e or "existente" in e for e in events)

        write_tools = {"crear_tarea", "guardar_nota", "completar_tarea"}
        seen_writes: dict[str, str] = {}
        pending: list[dict[str, Any]] = []

        def execute(name: str, args: dict[str, Any]) -> str:
            if name in write_tools:
                key = json.dumps([name, args], sort_keys=True, ensure_ascii=False, default=str)
                if key in seen_writes:
                    return seen_writes[key]
                try:
                    approval = self.request_tool_approval(name, args)
                except (ValueError, TypeError) as exc:
                    return f"Acción rechazada: {exc}"
                pending.append(approval)
                result = (f"ACCIÓN PENDIENTE DE CONFIRMACIÓN. ID: {approval['approval_id']}. "
                          "No se ha ejecutado. No afirmes que se completó.")
                seen_writes[key] = result
                events.append(f"Confirmación requerida: {name}")
                return result
            with self._state_lock:
                result, label = run_tool(name, args, self.settings.db_path, web,
                    permissions=ToolPermissions(allow_writes=False, allow_web=web))
            if label:
                events.append(label)
            return result

        chunks: list[str] = []
        used_ollama = False
        if ctx["can_use_ollama"]:
            try:
                for token in self.llm.chat_with_tools(
                    ctx["messages"],
                    ctx["system_prompt"],
                    ctx["target_model"],
                    tool_specs(web, already_saved),
                    execute,
                ):
                    chunks.append(token)
                    yield {"type": "token", "token": token}
                used_ollama = True
            except Exception as exc:
                fallback = self._offline_fallback_reply(
                    ctx["clean_msg"], ctx["prediction"], ctx["tools_out"], ctx["hits"], error=str(exc)
                )
                chunks = [fallback]
                yield {"type": "token", "token": fallback}
        else:
            fallback = self._offline_fallback_reply(
                ctx["clean_msg"], ctx["prediction"], ctx["tools_out"], ctx["hits"], allow_writes=False
            )
            chunks = [fallback]
            yield {"type": "token", "token": fallback}

        full_reply = "".join(chunks).strip()
        with self._state_lock:
            for role, text in (("user", ctx["clean_msg"]), ("assistant", full_reply)):
                save_chat_message(
                    self.settings.db_path, role, text,
                    intent=ctx["intent"], conversation_id=ctx["conversation_id"],
                )

        yield {**payload("done", used_ollama), "reply": full_reply,
               "pending_approvals": pending}

    def retrain_from_usage(self, epochs: int = 100) -> dict[str, Any]:
        """Reentrena la red neuronal interna con todos los ejemplos acumulados."""
        with self._state_lock:
            metrics = train_intent_model(
                checkpoint_path=self.settings.nn_checkpoint_path,
                samples_path=self.samples_path,
                epochs=epochs,
            )
            self.classifier.reload()
            return metrics.to_dict()

    def learn_from_feedback(
        self,
        user_message: str,
        assistant_reply: str,
        predicted_intent: str,
        rating: int,
        target_intent: str | None = None,
        preference_note: str | None = None,
    ) -> dict[str, Any]:
        """Aprende de una interacción: refuerza/corrige IntentNet y guarda estilo."""
        resolved_intent = target_intent or predicted_intent
        if resolved_intent not in VALID_INTENTS:
            resolved_intent = "chat_general"

        with self._state_lock:
            fb = save_feedback(
                self.settings.db_path,
                user_message=user_message,
                assistant_reply=assistant_reply,
                predicted_intent=predicted_intent,
                target_intent=resolved_intent,
                rating=rating,
            )
            if user_message.strip():
                add_custom_sample(self.samples_path, user_message.strip(), resolved_intent)
            if preference_note and preference_note.strip():
                save_preference(
                    self.settings.db_path, preference_note.strip(), source="feedback"
                )
            metrics = train_intent_model(
                checkpoint_path=self.settings.nn_checkpoint_path,
                samples_path=self.samples_path,
                epochs=100,
            )
            self.classifier.reload()

        return {
            "feedback": fb,
            "neural_net": metrics.to_dict(),
            "learning": self.learning_summary(),
        }

    def learning_summary(self) -> dict[str, Any]:
        custom_count = 0
        if self.samples_path.exists():
            try:
                custom_count = len(
                    json.loads(self.samples_path.read_text(encoding="utf-8"))
                )
            except Exception:
                custom_count = 0
        return {
            "preferences": list_preferences(self.settings.db_path),
            "stats": learning_stats(self.settings.db_path),
            "custom_samples_count": custom_count,
            "neural_net": self.classifier.info(),
        }

    def _offline_fallback_reply(
        self,
        message: str,
        prediction: dict[str, Any],
        tools_out: dict[str, Any],
        hits: list[Any],
        error: str | None = None,
        allow_writes: bool = False,
    ) -> str:
        if allow_writes:
            with self._state_lock:
                offline = self._offline_write_actions(message, prediction["intent"])
            tools_out["tool_events"].extend(offline["tool_events"])
            tools_out["extra_context"].extend(offline["extra_context"])
        parts: list[str] = [
            f"**Red neuronal de Nathaly:** intención `{prediction['intent']}` "
            f"(confianza {prediction['confidence']:.0%})."
        ]
        if tools_out["extra_context"]:
            parts.append("\n".join(tools_out["extra_context"]))
        if hits:
            snippets = "\n".join(
                f"- **{h.filename}** (frag #{h.chunk_index}): {h.text[:260]}..."
                for h in hits
            )
            parts.append(f"**Coincidencias en tus documentos:**\n{snippets}")
        if error:
            parts.append(f"⚠️ No pude obtener respuesta del modelo Ollama: `{error}`")
        else:
            parts.append(
                "ℹ️ **Ollama aún no está activo o no tiene un modelo descargado.** "
                "Tus herramientas locales, notas, red neuronal PyTorch y búsqueda en documentos ya funcionan; "
                "para respuestas conversacionales completas ejecuta `scripts/setup_ollama.ps1`."
            )
        return "\n\n".join(parts)
