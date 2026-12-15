"""Interfaz de línea de comandos para Nathaly."""

from __future__ import annotations

import argparse
import json
import os

import uvicorn

from .agent import PersonalAssistant
from .config import Settings, default_base_dir
from .extras import load_env_file
from .neural_net import train_intent_model
from .tools import get_system_info
from .voice import voice_capabilities


def main() -> None:
    parser = argparse.ArgumentParser(prog="mi-ia", description="Nathaly - IA Local Personal")
    sub = parser.add_subparsers(dest="command", required=True)

    serve_p = sub.add_parser("serve", help="Inicia la interfaz web de Nathaly")
    serve_p.add_argument("--host", default="127.0.0.1")
    serve_p.add_argument("--port", type=int, default=8000)

    sub.add_parser("chat", help="Inicia un chat interactivo con Nathaly en consola")
    sub.add_parser("index-docs", help="Indexa los documentos de data/docs")

    train_p = sub.add_parser("train-nn", help="Entrena la red neuronal PyTorch")
    train_p.add_argument("--epochs", type=int, default=120)
    train_p.add_argument("--lr", type=float, default=0.015)

    sub.add_parser("doctor", help="Muestra el diagnóstico del sistema y modelos")

    args = parser.parse_args()
    load_env_file(default_base_dir() / "data" / "config.env")
    settings = Settings()
    settings.ensure_dirs()

    if args.command == "serve":
        if args.host != "127.0.0.1":
            if not os.environ.get("NATHALY_PASSWORD"):
                parser.error("Para abrirla a tu red define NATHALY_PASSWORD en data/config.env")
            os.environ.setdefault(
                "NATHALY_ALLOWED_HOSTS", "*" if args.host == "0.0.0.0" else args.host
            )
        uvicorn.run(
            "mi_ia_local.web:app",
            host=args.host,
            port=args.port,
            reload=False,
        )
    elif args.command == "index-docs":
        assistant = PersonalAssistant(settings)
        res = assistant.sync_documents()
        print(json.dumps(res, ensure_ascii=False, indent=2))
    elif args.command == "train-nn":
        metrics = train_intent_model(
            checkpoint_path=settings.nn_checkpoint_path,
            samples_path=settings.models_dir / "intent_samples.json",
            epochs=args.epochs,
            lr=args.lr,
        )
        print(json.dumps(metrics.to_dict(), ensure_ascii=False, indent=2))
    elif args.command == "doctor":
        assistant = PersonalAssistant(settings)
        report = {
            "name": "Nathaly",
            "system": get_system_info(settings),
            "ollama": assistant.llm.status(),
            "neural_net": assistant.classifier.info(),
            "voice": voice_capabilities(),
        }
        print(json.dumps(report, ensure_ascii=False, indent=2))
    elif args.command == "chat":
        assistant = PersonalAssistant(settings)
        assistant.sync_documents()
        print("Nathaly lista. Escribe 'salir' para terminar.\n")
        while True:
            try:
                user_msg = input("Tú: ").strip()
            except (EOFError, KeyboardInterrupt):
                break
            if not user_msg or user_msg.lower() in {"salir", "exit", "quit"}:
                break
            print("\nNathaly: ", end="", flush=True)
            for ev in assistant.chat_stream(user_msg):
                if ev["type"] == "token":
                    print(ev["token"], end="", flush=True)
            print("\n")


if __name__ == "__main__":
    main()
