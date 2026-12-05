"""Train a reproducible PyTorch MLP and save model + preprocessing metadata."""
from pathlib import Path
import json
import random

import numpy as np
import pandas as pd
import torch
from torch import nn
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data" / "delivery_data.csv"
ART = ROOT / "artifacts"
FEATURES = ["distance_km", "weather", "traffic_level", "courier_load", "package_weight_kg", "hour"]
CLASS_NAMES = ["Низкий риск", "Средний риск", "Высокий риск"]


class DeliveryNet(nn.Module):
    def __init__(self, input_size: int = 6, num_classes: int = 3):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_size, 32), nn.ReLU(),
            nn.Linear(32, 16), nn.ReLU(),
            nn.Linear(16, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


def main() -> None:
    random.seed(42)
    np.random.seed(42)
    torch.manual_seed(42)

    if not DATA.is_file():
        raise FileNotFoundError(f"Не найден датасет: {DATA}. Проверьте data/delivery_data.csv")

    df = pd.read_csv(DATA)
    required = FEATURES + ["delay_risk"]
    missing = [column for column in required if column not in df.columns]
    if missing:
        raise ValueError(f"В датасете отсутствуют колонки: {missing}")
    if len(df) < 300:
        raise ValueError(f"Требуется минимум 300 объектов, найдено {len(df)}")
    if df[required].isna().any().any():
        raise ValueError("В датасете обнаружены пропущенные значения")

    X = df[FEATURES].to_numpy(dtype=np.float32)
    y = df["delay_risk"].to_numpy(dtype=np.int64)
    unique_classes = sorted(np.unique(y).tolist())
    if unique_classes != [0, 1, 2]:
        raise ValueError(f"Ожидались три класса [0, 1, 2], найдены: {unique_classes}")

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train).astype(np.float32)
    X_test_scaled = scaler.transform(X_test).astype(np.float32)

    model = DeliveryNet(input_size=len(FEATURES), num_classes=len(CLASS_NAMES))
    optimizer = torch.optim.Adam(model.parameters(), lr=0.01)
    criterion = nn.CrossEntropyLoss()
    x_tensor = torch.from_numpy(X_train_scaled)
    y_tensor = torch.from_numpy(y_train)

    epochs = 120
    for epoch in range(epochs):
        model.train()
        optimizer.zero_grad()
        loss = criterion(model(x_tensor), y_tensor)
        loss.backward()
        optimizer.step()
        if (epoch + 1) % 30 == 0:
            print(f"Epoch {epoch + 1:3d}/{epochs} | loss={loss.item():.4f}")

    model.eval()
    with torch.inference_mode():
        predictions = model(torch.from_numpy(X_test_scaled)).argmax(dim=1).numpy()
    accuracy = accuracy_score(y_test, predictions)
    macro_f1 = f1_score(y_test, predictions, average="macro")
    report = classification_report(
        y_test, predictions, labels=[0, 1, 2], target_names=CLASS_NAMES,
        output_dict=True, zero_division=0,
    )
    matrix = confusion_matrix(y_test, predictions, labels=[0, 1, 2]).tolist()

    ART.mkdir(parents=True, exist_ok=True)
    torch.save(model.state_dict(), ART / "model.pth")
    metadata = {
        "model": "PyTorch MLP",
        "model_version": "2.0.0",
        "features": FEATURES,
        "class_names": CLASS_NAMES,
        "mean": scaler.mean_.tolist(),
        "scale": scaler.scale_.tolist(),
        "accuracy": float(accuracy),
        "macro_f1": float(macro_f1),
        "classification_report": report,
        "confusion_matrix": matrix,
        "dataset_rows": int(len(df)),
        "train_rows": int(len(X_train)),
        "test_rows": int(len(X_test)),
        "class_distribution": {str(int(k)): int(v) for k, v in df["delay_risk"].value_counts().sort_index().items()},
        "data_source": "Синтетический датасет, созданный generate_data.py (seed=42)",
        "random_seed": 42,
        "epochs": epochs,
    }
    (ART / "metadata.json").write_text(
        json.dumps(metadata, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    print("\nРезультаты на тестовой выборке:")
    print(classification_report(y_test, predictions, target_names=CLASS_NAMES, zero_division=0))
    print(f"Accuracy: {accuracy:.4f} | Macro-F1: {macro_f1:.4f}")
    print(f"Обучающая выборка: {len(X_train)} | тестовая: {len(X_test)} | всего: {len(df)}")
    print(f"Модель и метаданные сохранены в: {ART}")


if __name__ == "__main__":
    main()
