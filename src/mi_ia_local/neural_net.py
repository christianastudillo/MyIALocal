"""Red neuronal propia en PyTorch para clasificación de intenciones y aprendizaje."""

from __future__ import annotations

import json
import random
import re
import unicodedata
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn

DEFAULT_SAMPLES: list[tuple[str, str]] = [
    # gestion_tareas: tareas estructuradas, prioridades y agenda
    ("crea una tarea para estudiar python mañana", "gestion_tareas"),
    ("agrega una tarea urgente para entregar el informe", "gestion_tareas"),
    ("registra como pendiente comprar materiales", "gestion_tareas"),
    ("programa una tarea para el viernes a las diez", "gestion_tareas"),
    ("anade a mis tareas revisar el proyecto", "gestion_tareas"),
    ("lista mis tareas pendientes", "gestion_tareas"),
    ("muestrame las tareas de hoy", "gestion_tareas"),
    ("que tareas tengo para mañana", "gestion_tareas"),
    ("consulta mi agenda semanal", "gestion_tareas"),
    ("tengo tareas urgentes", "gestion_tareas"),
    ("cuales son mis prioridades esta semana", "gestion_tareas"),
    ("muestrame las tareas vencidas", "gestion_tareas"),
    ("cuantas tareas me quedan por completar", "gestion_tareas"),
    ("marca la tarea tres como completada", "gestion_tareas"),
    ("completa la tarea de estudiar redes", "gestion_tareas"),
    ("terminé mi tarea de matematicas", "gestion_tareas"),
    ("busca la tarea de pagar internet", "gestion_tareas"),
    ("cambia la prioridad de mi tarea a alta", "gestion_tareas"),
    ("pospone la tarea de entregar el trabajo", "gestion_tareas"),
    ("elimina la tarea numero cinco", "gestion_tareas"),
    ("ordena mis tareas por fecha", "gestion_tareas"),
    ("que tengo programado en el calendario", "gestion_tareas"),
    ("crea un recordatorio con fecha para llamar al medico", "gestion_tareas"),
    ("revisa mis pendientes del proyecto nathaly", "gestion_tareas"),
    # buscar_documentos
    ("busca en mis documentos sobre el proyecto", "buscar_documentos"),
    ("que dice mi pdf acerca del contrato", "buscar_documentos"),
    ("resume el archivo que subi ayer", "buscar_documentos"),
    ("encuentra informacion en mis apuntes", "buscar_documentos"),
    ("consulta mis archivos locales sobre python", "buscar_documentos"),
    ("lee el documento de bienvenida", "buscar_documentos"),
    ("que tengo guardado en mis textos sobre ia", "buscar_documentos"),
    ("revisa mis pdfs y dime las fechas clave", "buscar_documentos"),
    ("busca en la carpeta docs el manual", "buscar_documentos"),
    ("en mis notas de pdf aparece algo de presupuestos", "buscar_documentos"),
    ("dame un resumen de mis documentos", "buscar_documentos"),
    ("busca referencias sobre redes neuronales en mis archivos", "buscar_documentos"),
    # nota_personal
    ("guarda una nota: comprar cafe manana", "nota_personal"),
    ("recuerdame llamar al dentista el viernes", "nota_personal"),
    ("anota que la reunion es a las cuatro", "nota_personal"),
    ("cuales son mis notas guardadas", "nota_personal"),
    ("muestrame mis recordatorios pendientes", "nota_personal"),
    ("apunta esta idea para mi app local", "nota_personal"),
    ("busca en mis notas personales sobre viajes", "nota_personal"),
    ("guarda esto en mi memoria personal", "nota_personal"),
    ("lista todas mis notas por favor", "nota_personal"),
    ("anota mi clave de wifi de invitados es 1234", "nota_personal"),
    ("tengo alguna nota sobre compras", "nota_personal"),
    ("escribe un recordatorio para estudiar pytorch", "nota_personal"),
    # herramienta_pc
    ("cuanta memoria ram y gpu tengo disponible", "herramienta_pc"),
    ("dime el estado de mi pc y tarjeta grafica", "herramienta_pc"),
    ("que hora y fecha es hoy", "herramienta_pc"),
    ("muestra los archivos en mi carpeta de documentos", "herramienta_pc"),
    ("cuanto espacio libre hay en el disco", "herramienta_pc"),
    ("revisa las especificaciones de mi equipo", "herramienta_pc"),
    ("que modelos locales tengo disponibles", "herramienta_pc"),
    ("lista los archivos locales del proyecto", "herramienta_pc"),
    ("dime cuanta vram libre tiene mi nvidia", "herramienta_pc"),
    ("verifica el sistema y la cpu actual", "herramienta_pc"),
    ("que archivos he indexado hasta ahora", "herramienta_pc"),
    ("comprueba si ollama esta funcionando", "herramienta_pc"),
    # chat_general
    ("hola como estas hoy", "chat_general"),
    ("explicame que es una red neuronal", "chat_general"),
    ("ayudame a escribir un correo formal", "chat_general"),
    ("como funciona el descenso de gradiente", "chat_general"),
    ("dame tres ideas para aprender programacion", "chat_general"),
    ("traduce este parrafo al ingles", "chat_general"),
    ("escribeme una funcion en python para ordenar listas", "chat_general"),
    ("cual es la diferencia entre cpu y gpu", "chat_general"),
    ("cuentame un dato curioso de ciencia", "chat_general"),
    ("por que el cielo es azul", "chat_general"),
    ("puedes explicarme backpropagation de forma simple", "chat_general"),
    ("gracias por tu ayuda", "chat_general"),
    ("dame el enlace de descarga a minikube", "chat_general"),
    ("como instalo docker en windows", "chat_general"),
    ("cual es la pagina oficial para descargar python", "chat_general"),
    ("dame un comando para crear un cluster kubernetes", "chat_general"),
    ("que es una api rest y para que sirve", "chat_general"),
    ("ayudame a resolver este error de git", "chat_general"),
]


def normalize_text(text: str) -> str:
    """Normaliza minúsculas, acentos y signos para vectorización robusta."""
    text = text.lower().strip()
    text = unicodedata.normalize("NFKD", text)
    text = "".join(ch for ch in text if not unicodedata.combining(ch))
    text = re.sub(r"[^a-z0-9\s]", " ", text)
    return re.sub(r"\s+", " ", text).strip()


def extract_features(text: str) -> list[str]:
    """Extrae palabras, bigramas y subpalabras (3-4 chars) para generalizar en español."""
    norm = normalize_text(text)
    if not norm:
        return []
    words = norm.split()
    bigrams = [f"{words[i]}_{words[i + 1]}" for i in range(len(words) - 1)]
    char_ngrams: list[str] = []
    for word in words:
        padded = f"<{word}>"
        for n in (3, 4):
            if len(padded) >= n:
                char_ngrams.extend(
                    f"c{n}:{padded[i : i + n]}" for i in range(len(padded) - n + 1)
                )
    return words + bigrams + char_ngrams


def select_device(prefer_gpu: bool = True) -> torch.device:
    """Selecciona CUDA si está disponible y operativo; si no, CPU."""
    if prefer_gpu and torch.cuda.is_available():
        try:
            probe = torch.zeros(1, device="cuda")
            _ = probe + 1
            return torch.device("cuda")
        except Exception:
            return torch.device("cpu")
    return torch.device("cpu")


class IntentNet(nn.Module):
    """Red neuronal multicapa (MLP) para clasificar intenciones de usuario."""

    def __init__(self, input_dim: int, hidden_dim: int, num_classes: int) -> None:
        super().__init__()
        mid_dim = max(16, hidden_dim // 2)
        self.net = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(0.15),
            nn.Linear(hidden_dim, mid_dim),
            nn.ReLU(),
            nn.Linear(mid_dim, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


@dataclass
class TrainMetrics:
    device: str
    epochs: int
    final_loss: float
    train_accuracy: float
    val_accuracy: float
    num_samples: int
    vocab_size: int
    param_count: int
    classes: list[str]
    loss_history: list[float]
    checkpoint_path: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "device": self.device,
            "epochs": self.epochs,
            "final_loss": round(self.final_loss, 4),
            "train_accuracy": round(self.train_accuracy, 4),
            "val_accuracy": round(self.val_accuracy, 4),
            "num_samples": self.num_samples,
            "vocab_size": self.vocab_size,
            "param_count": self.param_count,
            "classes": self.classes,
            "loss_history": [round(v, 4) for v in self.loss_history],
            "checkpoint_path": self.checkpoint_path,
        }


def load_samples(samples_path: Path | None = None) -> list[tuple[str, str]]:
    """Carga ejemplos personalizados si existen, combinados con los base."""
    samples = list(DEFAULT_SAMPLES)
    if samples_path and samples_path.exists():
        raw = json.loads(samples_path.read_text(encoding="utf-8"))
        for item in raw:
            text = str(item.get("text", "")).strip()
            label = str(item.get("label", "")).strip()
            if text and label:
                samples.append((text, label))
    return samples


def add_custom_sample(samples_path: Path, text: str, label: str) -> list[dict[str, str]]:
    """Agrega o actualiza un ejemplo de entrenamiento personalizado en JSON."""
    samples_path.parent.mkdir(parents=True, exist_ok=True)
    existing: list[dict[str, str]] = []
    if samples_path.exists():
        existing = json.loads(samples_path.read_text(encoding="utf-8"))
    clean_text = text.strip()
    clean_label = label.strip()
    norm_new = normalize_text(clean_text)
    existing = [
        item for item in existing if normalize_text(str(item.get("text", ""))) != norm_new
    ]
    existing.append({"text": clean_text, "label": clean_label})
    samples_path.write_text(
        json.dumps(existing, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    return existing


def _build_vocab(samples: list[tuple[str, str]]) -> dict[str, int]:
    vocab: dict[str, int] = {}
    for text, _ in samples:
        for tok in extract_features(text):
            if tok not in vocab:
                vocab[tok] = len(vocab)
    return vocab


def _vectorize_batch(texts: list[str], vocab: dict[str, int]) -> torch.Tensor:
    matrix = torch.zeros((len(texts), len(vocab)), dtype=torch.float32)
    for row, text in enumerate(texts):
        feats = extract_features(text)
        for tok in feats:
            idx = vocab.get(tok)
            if idx is not None:
                matrix[row, idx] += 1.0
        norm = matrix[row].norm()
        if norm > 0:
            matrix[row] /= norm
    return matrix


def train_intent_model(
    checkpoint_path: Path,
    samples_path: Path | None = None,
    epochs: int = 120,
    lr: float = 0.015,
    hidden_dim: int = 64,
    seed: int = 42,
    prefer_gpu: bool = True,
) -> TrainMetrics:
    """Entrena la red neuronal desde cero y guarda sus pesos."""
    torch.manual_seed(seed)
    rng = random.Random(seed)

    samples = load_samples(samples_path)
    classes = sorted({label for _, label in samples})
    label_to_idx = {c: i for i, c in enumerate(classes)}

    by_class: dict[str, list[tuple[str, str]]] = {c: [] for c in classes}
    for item in samples:
        by_class[item[1]].append(item)

    train_data: list[tuple[str, str]] = []
    val_data: list[tuple[str, str]] = []
    for cls in classes:
        cls_items = by_class[cls]
        rng.shuffle(cls_items)
        val_n = max(1, round(len(cls_items) * 0.2)) if len(cls_items) > 1 else 0
        val_data.extend(cls_items[:val_n])
        train_data.extend(cls_items[val_n:] or cls_items)

    if not val_data:
        val_data = train_data[-max(1, len(train_data) // 5) :]

    vocab = _build_vocab(train_data)
    X_train = _vectorize_batch([t for t, _ in train_data], vocab)
    y_train = torch.tensor([label_to_idx[l] for _, l in train_data], dtype=torch.long)

    X_val = _vectorize_batch([t for t, _ in val_data], vocab)
    y_val = torch.tensor([label_to_idx[l] for _, l in val_data], dtype=torch.long)

    device = select_device(prefer_gpu=prefer_gpu)
    model = IntentNet(
        input_dim=len(vocab), hidden_dim=hidden_dim, num_classes=len(classes)
    ).to(device)

    X_train_d, y_train_d = X_train.to(device), y_train.to(device)
    X_val_d, y_val_d = X_val.to(device), y_val.to(device)

    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)

    loss_history: list[float] = []
    for _ in range(epochs):
        model.train()
        optimizer.zero_grad()
        logits = model(X_train_d)
        loss = criterion(logits, y_train_d)
        loss.backward()
        optimizer.step()
        loss_history.append(float(loss.item()))

    model.eval()
    with torch.no_grad():
        train_preds = model(X_train_d).argmax(dim=1)
        train_acc = float((train_preds == y_train_d).float().mean().item())
        val_preds = model(X_val_d).argmax(dim=1)
        val_acc = float((val_preds == y_val_d).float().mean().item())

    checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "state_dict": {k: v.cpu() for k, v in model.state_dict().items()},
        "vocab": vocab,
        "classes": classes,
        "hidden_dim": hidden_dim,
        "metrics": {
            "device": str(device),
            "epochs": epochs,
            "final_loss": loss_history[-1],
            "train_accuracy": train_acc,
            "val_accuracy": val_acc,
            "num_samples": len(samples),
            "vocab_size": len(vocab),
            "param_count": sum(p.numel() for p in model.parameters()),
        },
    }
    torch.save(payload, checkpoint_path)

    return TrainMetrics(
        device=str(device),
        epochs=epochs,
        final_loss=loss_history[-1],
        train_accuracy=train_acc,
        val_accuracy=val_acc,
        num_samples=len(samples),
        vocab_size=len(vocab),
        param_count=payload["metrics"]["param_count"],
        classes=classes,
        loss_history=loss_history,
        checkpoint_path=str(checkpoint_path),
    )


class IntentClassifier:
    """Wrapper de inferencia para la red neuronal entrenada."""

    def __init__(self, checkpoint_path: Path, samples_path: Path | None = None) -> None:
        self.checkpoint_path = checkpoint_path
        self.samples_path = samples_path
        self._model: IntentNet | None = None
        self._vocab: dict[str, int] = {}
        self._classes: list[str] = []
        self._metrics: dict[str, Any] = {}

    def ensure_loaded(self) -> None:
        if self._model is not None:
            return
        if not self.checkpoint_path.exists():
            train_intent_model(
                checkpoint_path=self.checkpoint_path,
                samples_path=self.samples_path,
            )
        checkpoint = torch.load(
            self.checkpoint_path, map_location="cpu", weights_only=True
        )
        expected_classes = sorted({label for _, label in load_samples(self.samples_path)})
        if sorted(checkpoint["classes"]) != expected_classes:
            train_intent_model(
                checkpoint_path=self.checkpoint_path,
                samples_path=self.samples_path,
            )
            checkpoint = torch.load(
                self.checkpoint_path, map_location="cpu", weights_only=True
            )
        self._vocab = checkpoint["vocab"]
        self._classes = checkpoint["classes"]
        hidden_dim = int(checkpoint["hidden_dim"])
        self._metrics = checkpoint.get("metrics", {})
        model = IntentNet(
            input_dim=len(self._vocab),
            hidden_dim=hidden_dim,
            num_classes=len(self._classes),
        )
        model.load_state_dict(checkpoint["state_dict"])
        model.eval()
        self._model = model

    def reload(self) -> None:
        self._model = None
        self.ensure_loaded()

    def info(self) -> dict[str, Any]:
        self.ensure_loaded()
        return {
            "checkpoint": str(self.checkpoint_path),
            "classes": self._classes,
            "vocab_size": len(self._vocab),
            "cuda_available": torch.cuda.is_available(),
            **self._metrics,
        }

    def predict(self, text: str) -> dict[str, Any]:
        self.ensure_loaded()
        assert self._model is not None
        x = _vectorize_batch([text], self._vocab)
        with torch.no_grad():
            logits = self._model(x)
            probs = torch.softmax(logits, dim=1)[0]
        prob_map = {
            cls: round(float(probs[i].item()), 4) for i, cls in enumerate(self._classes)
        }
        best_idx = int(torch.argmax(probs).item())
        return {
            "intent": self._classes[best_idx],
            "confidence": round(float(probs[best_idx].item()), 4),
            "probabilities": prob_map,
        }
