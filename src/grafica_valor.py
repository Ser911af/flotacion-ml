"""Gráfica para el caso: cuánto baja el error cada opción frente a hoy (lab con 2 h de atraso)."""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

R = Path("reports")
lstm = json.loads((R / "metricas_lstm.json").read_text(encoding="utf-8"))
mae = {r["modelo"]: r["MAE"] for r in lstm["lab_retraso_2h"]["comparacion"]}
mae1 = {r["modelo"]: r["MAE"] for r in lstm["lab_retraso_1h"]["comparacion"]}
hoy = mae["ultimo_resultado_lab"]
opciones = [
    ("Red neuronal LSTM", mae["lstm"]),
    ("Gradient boosting", mae["gradient_boosting"]),
    ("Laboratorio en 1 h\nen vez de 2 h", mae1["ultimo_resultado_lab"]),
    ("Laboratorio en 1 h\n+ modelo", mae1["promedio_lstm_y_gbm"]),
]
mejoras = [(n, (hoy - v) / hoy * 100) for n, v in opciones]
fig, ax = plt.subplots(figsize=(8, 3.6))
colores = ["#9aa5b1", "#9aa5b1", "#1f6f5c", "#1f6f5c"]
barras = ax.barh([n for n, _ in mejoras][::-1], [m for _, m in mejoras][::-1], color=colores[::-1])
for b, (_, m) in zip(barras, mejoras[::-1]):
    ax.text(b.get_width() + 0.5, b.get_y() + b.get_height() / 2, f"{m:.0f} %", va="center", fontsize=11)
ax.set_xlabel("Reducción del error frente a hoy (lab con 2 h de atraso)")
ax.set_title("Dónde está el valor: acelerar el laboratorio rinde unas 10 veces más que el modelo", fontsize=11)
ax.spines[["top", "right"]].set_visible(False); ax.set_xlim(0, max(m for _, m in mejoras) * 1.2)
fig.tight_layout(); fig.savefig(R / "donde_esta_el_valor.png", dpi=150)
print({n.replace(chr(10), ' '): round(m, 1) for n, m in mejoras})
