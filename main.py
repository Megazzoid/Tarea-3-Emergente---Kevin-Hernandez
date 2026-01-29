# Tarea 3 - PyTorch - Fashion MNIST 
# KEVIN HERNANDEZ 

import os
import json
import time
from dataclasses import dataclass, asdict
from typing import List, Dict, Tuple, Optional

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, Dataset
from torchvision import datasets, transforms

import matplotlib.pyplot as plt


# Clases originales de FashionMNIST
FASHION10_CLASSES = [
    "T-shirt/top", "Trouser", "Pullover", "Dress", "Coat",
    "Sandal", "Shirt", "Sneaker", "Bag", "Ankle boot"
]

# Clases simplificadas (4 clases) 
SIMPLIFIED4_CLASSES = ["Top", "Bottom", "Footwear", "Bag"]

# Mapeo de las 10 clases originales a las 4 clases simplificadas
FASHION10_TO_4 = {
    0: 0,  # T-shirt/top -> Top
    2: 0,  # Pullover -> Top
    4: 0,  # Coat -> Top
    6: 0,  # Shirt -> Top
    1: 1,  # Trouser -> Bottom
    3: 1,  # Dress -> Bottom
    5: 2,  # Sandal -> Footwear
    7: 2,  # Sneaker -> Footwear
    9: 2,  # Ankle boot -> Footwear
    8: 3,  # Bag -> Bag
}

# Normalización de los INPUTS (cálculo de mean y std sobre todo el dataset)
ds = datasets.FashionMNIST("./data", train=True, download=True, transform=transforms.ToTensor())
dl = DataLoader(ds, batch_size=512, shuffle=False)

s = ss = n = 0
for x, _ in dl:
    s  += x.sum()
    ss += (x*x).sum()
    n  += x.numel()

FASHION_MEAN = (s / n).item()
FASHION_STD  = ((ss / n - FASHION_MEAN**2) ** 0.5).item()

# Se crea la configuración del modelo y entrenamiento
@dataclass
class ModelConfig:
    dataset_mode: str = "fashion10"  # "fashion10" o "simplified4"
    architecture: str = "rectangular"  # "rectangular" o "convolucional"
    hidden_layers: int = 2
    hidden_units: int = 512  # solo aplica a rectangular
    dropout: float = 0.0
    batchnorm: bool = False

    # Entrenamiento
    optimizer: str = "adam"  # "adam" o "sgd"
    lr: float = 1e-3
    weight_decay: float = 0.0
    momentum: float = 0.9 
    batch_size: int = 128

    # Reproducibilidad
    seed: int = 42

# Función para limpiar pantalla
def clear_screen():
    os.system("cls" if os.name == "nt" else "clear")

# Configurar seed para reproducibilidad
def set_seed(seed: int):
    torch.manual_seed(seed)
    np.random.seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


# -----------------------------
# FUNCIONES AUXILIARES DE INPUT
# -----------------------------

# Funciones de prompt para entrada de usuario
def prompt_int(msg: str, default: int, min_v: Optional[int] = None, max_v: Optional[int] = None) -> int:
    raw = input(f"{msg} [default={default}]: ").strip()
    if raw == "":
        return default
    try:
        v = int(raw)
        if min_v is not None and v < min_v:
            print(f"Valor mínimo permitido: {min_v}. Usando {default}.")
            return default
        if max_v is not None and v > max_v:
            print(f"Valor máximo permitido: {max_v}. Usando {default}.")
            return default
        return v
    except ValueError:
        print(f"Entrada inválida. Usando {default}.")
        return default

# Función de prompt para float
def prompt_float(msg: str, default: float, min_v: Optional[float] = None, max_v: Optional[float] = None) -> float:
    raw = input(f"{msg} [default={default}]: ").strip()
    if raw == "":
        return default
    try:
        v = float(raw)
        if min_v is not None and v < min_v:
            print(f"Valor mínimo permitido: {min_v}. Usando {default}.")
            return default
        if max_v is not None and v > max_v:
            print(f"Valor máximo permitido: {max_v}. Usando {default}.")
            return default
        return v
    except ValueError:
        print(f"Entrada inválida. Usando {default}.")
        return default

# Función de prompt para booleano
def prompt_bool(msg: str, default: bool) -> bool:
    d = "y" if default else "n"
    raw = input(f"{msg} [y/n, default={d}]: ").strip().lower()
    if raw == "":
        return default
    return raw in ("y", "yes", "s", "si", "sí", "1", "true", "t")

# Función de prompt para elección entre opciones
def prompt_choice(msg: str, choices: List[str], default: str) -> str:
    choices_lower = [c.lower() for c in choices]
    raw = input(f"{msg} {choices} [default={default}]: ").strip().lower()
    if raw == "":
        return default
    if raw in choices_lower:
        return choices[choices_lower.index(raw)]
    print(f"Opción inválida. Usando {default}.")
    return default

# Funciones auxiliares para tamaños de salida y nombres de clases
def get_output_size_and_names(dataset_mode: str) -> Tuple[int, List[str]]:
    if dataset_mode == "fashion10":
        return 10, FASHION10_CLASSES
    if dataset_mode == "simplified4":
        return 4, SIMPLIFIED4_CLASSES
    raise ValueError("dataset_mode debe ser 'fashion10' o 'simplified4'")

# Función para interpolar tamaños de capas ocultas
def interpolated_hidden_sizes(input_size: int, output_size: int, hidden_layers: int) -> List[int]:
    """
    Interpolación lineal entre input_size y output_size
    Para i=1..H: n_i = round(input + (output-input) * i/(H+1))
    Ejemplo: 784->10 con H=2: i=1 => 526, i=2 => 258
    """
    sizes = []
    for i in range(1, hidden_layers + 1):
        n_i = int(round(input_size + (output_size - input_size) * (i / (hidden_layers + 1))))
        sizes.append(n_i)
    return sizes


# -----------------------------
# DATASET WRAPPERS
# -----------------------------

# Wrapper para remapear etiquetas del dataset
class RemappedDataset(Dataset):
    def __init__(self, base_dataset: Dataset, mapping: Dict[int, int]):
        self.base = base_dataset
        self.mapping = mapping

    def __len__(self):
        return len(self.base)

    def __getitem__(self, idx):
        x, y = self.base[idx]
        y2 = self.mapping[int(y)]
        return x, y2


# Función para construir dataloaders
def build_dataloaders(cfg: ModelConfig, data_dir: str = "./data") -> Tuple[DataLoader, DataLoader, List[str]]:
    set_seed(cfg.seed)

    tfm = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((FASHION_MEAN,), (FASHION_STD,))
    ])

    train_ds = datasets.FashionMNIST(root=data_dir, train=True, download=True, transform=tfm)
    test_ds = datasets.FashionMNIST(root=data_dir, train=False, download=True, transform=tfm)

    _, class_names = get_output_size_and_names(cfg.dataset_mode)

    if cfg.dataset_mode == "simplified4":
        train_ds = RemappedDataset(train_ds, FASHION10_TO_4)
        test_ds = RemappedDataset(test_ds, FASHION10_TO_4)

    train_loader = DataLoader(train_ds, batch_size=cfg.batch_size, shuffle=True, num_workers=2, pin_memory=True)
    test_loader = DataLoader(test_ds, batch_size=cfg.batch_size, shuffle=False, num_workers=2, pin_memory=True)

    return train_loader, test_loader, class_names


# -----------------------------
# MODELO
# -----------------------------

# Definición del modelo MLP
class MLP(nn.Module):
    def __init__(self, input_size: int, hidden_sizes: List[int], output_size: int,
                 dropout: float = 0.0, batchnorm: bool = False):
        super().__init__()

        layers: List[nn.Module] = []
        prev = input_size

        # Construcción de capas ocultas
        for h in hidden_sizes:
            layers.append(nn.Linear(prev, h))
            if batchnorm:
                layers.append(nn.BatchNorm1d(h))
            layers.append(nn.ReLU())
            if dropout and dropout > 0:
                layers.append(nn.Dropout(dropout))
            prev = h

        # Capa de salida
        layers.append(nn.Linear(prev, output_size))
        self.net = nn.Sequential(*layers)

    def forward(self, x):
        x = x.view(x.size(0), -1)
        return self.net(x)


# Función para construir el modelo desde la configuración
def build_model_from_config(cfg: ModelConfig) -> nn.Module:
    input_size = 784
    output_size, _ = get_output_size_and_names(cfg.dataset_mode)

    # Validaciones
    if cfg.hidden_layers < 0:
        raise ValueError("hidden_layers no puede ser negativo")

    # Construcción de hidden_sizes
    # Rectangular
    if cfg.architecture == "rectangular":
        hidden_sizes = [cfg.hidden_units] * cfg.hidden_layers
    # Convolucional
    elif cfg.architecture == "convolucional":
        hidden_sizes = interpolated_hidden_sizes(input_size, output_size, cfg.hidden_layers)
    else:
        raise ValueError("architecture debe ser 'rectangular' o 'convolucional'")

    return MLP(
        input_size=input_size,
        hidden_sizes=hidden_sizes,
        output_size=output_size,
        dropout=cfg.dropout,
        batchnorm=cfg.batchnorm
    )

# Función para construir el optimizador
def build_optimizer(cfg: ModelConfig, model: nn.Module):
    if cfg.optimizer.lower() == "adam":
        return optim.Adam(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
    if cfg.optimizer.lower() == "sgd":
        return optim.SGD(model.parameters(), lr=cfg.lr, momentum=cfg.momentum, weight_decay=cfg.weight_decay)
    raise ValueError("optimizer debe ser 'adam' o 'sgd'")


# -----------------------------
# MÉTRICAS, EVALUACIÓN Y PLOTS
# -----------------------------

# Evaluación del modelo
@torch.no_grad()
def evaluate(model: nn.Module, loader: DataLoader, device: torch.device, num_classes: int):
    model.eval()
    all_preds = []
    all_labels = []

    for x, y in loader:
        x = x.to(device)
        y = y.to(device)
        logits = model(x)
        preds = torch.argmax(logits, dim=1)
        all_preds.append(preds.cpu().numpy())
        all_labels.append(y.cpu().numpy())

    y_pred = np.concatenate(all_preds)
    y_true = np.concatenate(all_labels)

    cm = np.zeros((num_classes, num_classes), dtype=np.int64)
    for t, p in zip(y_true, y_pred):
        cm[int(t), int(p)] += 1

    acc = float((y_pred == y_true).mean())

    precisions = []
    recalls = []
    for c in range(num_classes):
        tp = cm[c, c]
        fp = cm[:, c].sum() - tp
        fn = cm[c, :].sum() - tp
        prec = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        rec = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        precisions.append(float(prec))
        recalls.append(float(rec))

    precision_macro = float(np.mean(precisions))
    recall_macro = float(np.mean(recalls))

    return {
        "confusion_matrix": cm,
        "accuracy": acc,
        "precision_macro": precision_macro,
        "recall_macro": recall_macro,
        "precision_per_class": precisions,
        "recall_per_class": recalls
    }


# Función para plotear loss
def plot_loss(losses: List[float], title: str = "Loss por época"):
    plt.figure()
    plt.plot(range(1, len(losses) + 1), losses)
    plt.xlabel("Época")
    plt.ylabel("Loss")
    plt.title(title)
    plt.grid(True)
    plt.show()


# Función para plotear matriz de confusión
def plot_confusion_matrix(cm: np.ndarray, class_names: List[str], title: str = "Matriz de confusión"):
    plt.figure(figsize=(8, 6))
    plt.imshow(cm, interpolation="nearest")
    plt.title(title)
    plt.colorbar()
    tick_marks = np.arange(len(class_names))
    plt.xticks(tick_marks, class_names, rotation=45, ha="right")
    plt.yticks(tick_marks, class_names)

    # valores sobre la matriz (si no es enorme)
    if len(class_names) <= 10:
        thresh = cm.max() * 0.6 if cm.max() > 0 else 0
        for i in range(cm.shape[0]):
            for j in range(cm.shape[1]):
                plt.text(j, i, str(cm[i, j]),
                         ha="center", va="center",
                         color="white" if cm[i, j] > thresh else "black")

    plt.ylabel("Real")
    plt.xlabel("Predicho")
    plt.tight_layout()
    plt.show()


# -----------------------------
# ENTRENAMIENTO
# -----------------------------

# Función de entrenamiento
def train(model: nn.Module, loader: DataLoader, device: torch.device,
          epochs: int, cfg: ModelConfig) -> List[float]:
    model.train()
    optimizer = build_optimizer(cfg, model)
    criterion = nn.CrossEntropyLoss()

    losses = []

    for ep in range(1, epochs + 1):
        t0 = time.time()
        running_loss = 0.0
        total = 0

        for x, y in loader:
            x = x.to(device)
            y = y.to(device)

            optimizer.zero_grad(set_to_none=True)
            logits = model(x)
            loss = criterion(logits, y)
            loss.backward()
            optimizer.step()

            bs = x.size(0)
            running_loss += loss.item() * bs
            total += bs

        avg_loss = running_loss / max(total, 1)
        losses.append(float(avg_loss))
        dt = time.time() - t0
        print(f"Época {ep}/{epochs} | loss={avg_loss:.4f} | {dt:.1f}s")

    return losses


# -----------------------------
# MANEJO DE LOS .PTH / CHECKPOINTS
# -----------------------------

# Guardar checkpoint
def save_checkpoint(path: str, model: nn.Module, cfg: ModelConfig):
    payload = {
        "model_state": model.state_dict(),
        "config": asdict(cfg),
    }
    torch.save(payload, path)
    print(f"✅ Guardado: {path}")


# Cargar checkpoint
def load_checkpoint(path: str, device: torch.device) -> Tuple[nn.Module, ModelConfig]:
    payload = torch.load(path, map_location=device)
    cfg_dict = payload.get("config", {})
    cfg = ModelConfig(**cfg_dict)
    model = build_model_from_config(cfg)
    model.load_state_dict(payload["model_state"])
    model.to(device)
    print(f"✅ Cargado: {path}")
    return model, cfg


# -----------------------------
# MENU PRINCIPAL Y CONFIGURACIONES ASOCIADAS
# -----------------------------

# Configurar nueva red mediante prompts
def configure_new_model() -> ModelConfig:
    cfg = ModelConfig()

    print("\n=== Crear nueva red ===")
    cfg.dataset_mode = prompt_choice("Modo de dataset", ["fashion10", "simplified4"], cfg.dataset_mode)
    cfg.architecture = prompt_choice("Arquitectura", ["rectangular", "convolucional"], cfg.architecture)

    cfg.hidden_layers = prompt_int("N° capas ocultas", cfg.hidden_layers, min_v=0, max_v=20)

    if cfg.architecture == "rectangular":
        cfg.hidden_units = prompt_int("Neuronas por capa (rectangular)", cfg.hidden_units, min_v=1, max_v=4096)

    cfg.dropout = prompt_float("Dropout (0.0 a 0.8)", cfg.dropout, min_v=0.0, max_v=0.8)
    cfg.batchnorm = prompt_bool("BatchNorm", cfg.batchnorm)

    print("\n=== Opciones de entrenamiento ===")
    cfg.batch_size = prompt_int("Batch size", cfg.batch_size, min_v=16, max_v=2048)
    cfg.optimizer = prompt_choice("Optimizador", ["adam", "sgd"], cfg.optimizer)
    cfg.lr = prompt_float("Learning rate", cfg.lr, min_v=1e-6, max_v=1.0)
    cfg.weight_decay = prompt_float("Weight decay (L2)", cfg.weight_decay, min_v=0.0, max_v=1.0)
    if cfg.optimizer == "sgd":
        cfg.momentum = prompt_float("Momentum (solo SGD)", cfg.momentum, min_v=0.0, max_v=0.999)

    cfg.seed = prompt_int("Seed", cfg.seed, min_v=0, max_v=10_000_000)

    return cfg


# Imprimir resumen del modelo
def print_model_summary(cfg: ModelConfig):
    out_size, out_names = get_output_size_and_names(cfg.dataset_mode)
    if cfg.architecture == "rectangular":
        hidden_sizes = [cfg.hidden_units] * cfg.hidden_layers
    else:
        hidden_sizes = interpolated_hidden_sizes(784, out_size, cfg.hidden_layers)

    print("\n--- Config actual ---")
    print(json.dumps(asdict(cfg), indent=2, ensure_ascii=False))
    print("\n--- Arquitectura ---")
    print(f"784 -> {hidden_sizes} -> {out_size}")
    print(f"Clases: {out_names}")


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Dispositivo: {device}")

    model = None
    cfg = None
    train_loader = None
    test_loader = None
    class_names = None

    while True:
        print("\n==============================")
        print("Tarea 3 - PyTorch - FashionMNIST")
        print("1) Crear nueva red")
        print("2) Cargar red desde .pth")
        print("0) Salir")
        choice = input("Seleccione opción: ").strip()

        if choice == "0":
            break

        if choice == "1":
            cfg = configure_new_model()
            train_loader, test_loader, class_names = build_dataloaders(cfg)
            model = build_model_from_config(cfg).to(device)
            print_model_summary(cfg)

        elif choice == "2":
            path = input("Ruta .pth: ").strip()
            if not os.path.exists(path):
                print("❌ Archivo no existe.")
                continue
            model, cfg = load_checkpoint(path, device)
            train_loader, test_loader, class_names = build_dataloaders(cfg)
            print_model_summary(cfg)

        else:
            print("Opción inválida.")
            continue

        # Submenú (con red cargada/creada)
        while True:
            print("\n--- Menú de red ---")
            print("1) Entrenar (mostrar gráfico de loss)")
            print("2) Probar (matriz de confusión + métricas)")
            print("3) Guardar (.pth)")
            print("4) Ver configuración")
            print("5) Volver al menú principal")
            sub = input("Seleccione opción: ").strip()

            if sub == "5":
                break

            if sub == "4":
                print_model_summary(cfg)
                continue

            if sub == "1":
                if model is None:
                    print("Primero cree o cargue una red.")
                    continue
                epochs = prompt_int("N° épocas a entrenar", 5, min_v=1, max_v=500)
                losses = train(model, train_loader, device, epochs=epochs, cfg=cfg)
                plot_loss(losses, title="Loss por época")
                continue

            if sub == "2":
                if model is None:
                    print("Primero cree o cargue una red.")
                    continue
                out_size, _ = get_output_size_and_names(cfg.dataset_mode)
                metrics = evaluate(model, test_loader, device, num_classes=out_size)

                print("\n--- Métricas (test) ---")
                print(f"Accuracy:  {metrics['accuracy']:.4f}")
                print(f"Precision (macro): {metrics['precision_macro']:.4f}")
                print(f"Recall (macro):    {metrics['recall_macro']:.4f}")

                # Opcional: per-class
                show_pc = prompt_bool("¿Mostrar precision/recall por clase?", False)
                if show_pc:
                    for i, name in enumerate(class_names):
                        print(f"- {name:>12}: precision={metrics['precision_per_class'][i]:.4f}, "
                              f"recall={metrics['recall_per_class'][i]:.4f}")

                plot_confusion_matrix(metrics["confusion_matrix"], class_names, title="Matriz de confusión")
                continue

            if sub == "3":
                if model is None:
                    print("Primero cree o cargue una red.")
                    continue
                default_name = f"{cfg.dataset_mode}_{cfg.architecture}.pth"
                path = input(f"Nombre/ ruta para guardar [default={default_name}]: ").strip()
                if path == "":
                    path = default_name
                save_checkpoint(path, model, cfg)
                continue

            print("Opción inválida.")


if __name__ == "__main__":
    main()
