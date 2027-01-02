#!/usr/bin/env python3
"""Построение графиков обучения из JSONL-лога Mur."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def read_jsonl(path: Path) -> list[dict]:
    rows: list[dict] = []
    if not path.is_file():
        raise FileNotFoundError(f"Файл лога не найден: {path}")
    with path.open("r", encoding="utf-8") as stream:
        for line_no, line in enumerate(stream, 1):
            line = line.strip()
            if not line:
                continue
            try:
                item = json.loads(line)
            except json.JSONDecodeError as exc:
                print(f"Предупреждение: строка {line_no} пропущена: {exc}", file=sys.stderr)
                continue
            if not isinstance(item, dict):
                continue
            try:
                step = float(item["step"])
                loss = float(item["loss"])
                tok_s = float(item["tok_s"])
                elapsed_s = float(item["elapsed_s"])
            except (KeyError, TypeError, ValueError):
                # Для графика скорости обязательны step, tok_s и elapsed_s;
                # loss/val_loss могут отсутствовать в отдельных записях.
                continue
            val_loss = item.get("val_loss")
            try:
                val_loss = float(val_loss) if val_loss is not None else np.nan
            except (TypeError, ValueError):
                val_loss = np.nan
            if not np.isfinite([step, loss, tok_s, elapsed_s]).all():
                continue
            rows.append({
                "step": step, "loss": loss, "val_loss": val_loss,
                "tok_s": tok_s, "elapsed_s": elapsed_s,
            })
    if not rows:
        raise ValueError(f"В файле {path} не найдено корректных записей JSONL.")
    rows.sort(key=lambda x: x["step"])
    return rows


def rolling_mean(values: np.ndarray, window: int = 50) -> np.ndarray:
    if len(values) < 2:
        return values.copy()
    window = max(1, min(window, len(values)))
    weights = np.ones(window, dtype=float) / window
    return np.convolve(values, weights, mode="valid")


def configure_matplotlib() -> None:
    plt.rcParams["font.family"] = "DejaVu Sans"
    plt.rcParams["axes.unicode_minus"] = False
    plt.rcParams["figure.dpi"] = 100
    plt.rcParams["savefig.dpi"] = 100


def save_loss(rows: list[dict], out: Path) -> None:
    steps = np.array([r["step"] for r in rows], dtype=float)
    loss = np.array([r["loss"] for r in rows], dtype=float)
    val = np.array([r["val_loss"] for r in rows], dtype=float)
    fig, ax = plt.subplots(figsize=(16, 7))
    ax.plot(steps, loss, alpha=0.22, linewidth=0.8, label="Loss (исходный)")
    smoothed = rolling_mean(loss, 50)
    ax.plot(steps[len(steps) - len(smoothed):], smoothed, linewidth=1.8, label="Loss (сглаживание 50)")
    valid = np.isfinite(val)
    if valid.any():
        ax.plot(steps[valid], val[valid], alpha=0.22, linewidth=0.8, label="Val loss (исходный)")
        # Сглаживаем только последовательность доступных значений val_loss.
        val_smoothed = rolling_mean(val[valid], 50)
        valid_steps = steps[valid]
        ax.plot(valid_steps[len(valid_steps) - len(val_smoothed):], val_smoothed,
                linewidth=1.8, label="Val loss (сглаживание 50)")
    ax.set_title("Обучение Mur-1B: loss и val_loss")
    ax.set_xlabel("Шаг")
    ax.set_ylabel("Значение функции потерь")
    ax.grid(True, alpha=0.25)
    ax.legend()
    fig.tight_layout()
    fig.savefig(out, dpi=100, bbox_inches=None)
    plt.close(fig)


def save_speed(rows: list[dict], out: Path) -> None:
    elapsed = np.array([r["elapsed_s"] for r in rows], dtype=float)
    speed = np.array([r["tok_s"] for r in rows], dtype=float)
    order = np.argsort(elapsed)
    fig, ax = plt.subplots(figsize=(16, 7))
    ax.plot(elapsed[order] / 3600.0, speed[order], linewidth=1.2)
    ax.set_title("Скорость обучения Mur-1B")
    ax.set_xlabel("Время с начала лога, ч")
    ax.set_ylabel("Скорость, ток/с")
    ax.grid(True, alpha=0.25)
    fig.tight_layout()
    fig.savefig(out, dpi=100, bbox_inches=None)
    plt.close(fig)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--log", type=Path,
                        default=Path("train.log"),
                        help="Путь к JSONL-логу обучения")
    parser.add_argument("--out-dir", type=Path, default=Path("docs/assets"),
                        help="Каталог для PNG-графиков")
    args = parser.parse_args()
    try:
        configure_matplotlib()
        rows = read_jsonl(args.log)
        args.out_dir.mkdir(parents=True, exist_ok=True)
        loss_path = args.out_dir / "loss_curve.png"
        speed_path = args.out_dir / "tok_s.png"
        save_loss(rows, loss_path)
        save_speed(rows, speed_path)
    except (OSError, ValueError) as exc:
        print(f"Ошибка: {exc}", file=sys.stderr)
        return 1
    print(f"Готово: {loss_path} и {speed_path}")
    print(f"Обработано записей: {len(rows)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
