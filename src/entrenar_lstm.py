"""Sensor virtual de sílice con una red LSTM sobre la serie minuto a minuto.

Mismo escenario que entrenar_gbm.py: al cierre de la hora t se conocen las variables de
proceso hasta t y el laboratorio llega con RETRASO horas de atraso. La LSTM lee las
últimas VENTANA_H horas de proceso a resolución de 1 minuto (en vez del promedio horario)
y lo combina con el historial de laboratorio conocido. Predice el CAMBIO de la sílice
respecto al último resultado de laboratorio.

Uso: .venv/Scripts/python src/entrenar_lstm.py
"""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from torch import nn

RAW = Path("data/raw/MiningProcess_Flotation_Plant_Database.csv")
HORARIA = Path("data/flotacion_horaria.csv")
REPORTS = Path("reports")
OBJ = "% Silica Concentrate"
LAB = ["% Iron Feed", "% Silica Feed", "% Iron Concentrate", "% Silica Concentrate"]
CORTE_VAL = "2017-07-15"   # entrenamiento < CORTE_VAL <= validación (parada temprana) < CORTE
CORTE = "2017-08-01"       # prueba desde aquí: mismas horas que el gradient boosting
UMBRAL = 3.0
VENTANA_H = 3              # horas de historia de proceso que ve la red
PASOS_H = 60               # 1 paso por minuto (3 lecturas de 20 s)
SEMILLAS = [0, 1, 2]

torch.set_num_threads(4)


def serie_minutal() -> tuple[pd.DatetimeIndex, np.ndarray, list[str]]:
    """Matriz [hora, minuto, variable] con el promedio de cada minuto."""
    df = pd.read_csv(RAW, decimal=",", parse_dates=["date"])
    proceso = [c for c in df.columns if c not in LAB + ["date"]]
    df["paso"] = (df.groupby("date").cumcount() // 3).clip(upper=PASOS_H - 1)
    m = df.groupby(["date", "paso"])[proceso].mean()
    horas = pd.date_range(df["date"].min(), df["date"].max(), freq="h")
    idx = pd.MultiIndex.from_product([horas, range(PASOS_H)], names=["date", "paso"])
    m = m.reindex(idx)
    arr = m.to_numpy(dtype=np.float32).reshape(len(horas), PASOS_H, len(proceso))
    return horas, arr, proceso


class Sensor(nn.Module):
    def __init__(self, n_proc, n_lab, oculto=32):
        super().__init__()
        self.lstm = nn.LSTM(n_proc, oculto, batch_first=True)
        self.cabeza = nn.Sequential(nn.Linear(oculto + n_lab, 32), nn.ReLU(), nn.Dropout(0.2), nn.Linear(32, 1))

    def forward(self, seq, lab):
        _, (h, _) = self.lstm(seq)
        return self.cabeza(torch.cat([h[-1], lab], dim=1)).squeeze(1)


def metricas(y, pred, nombre):
    y, pred = np.asarray(y), np.asarray(pred)
    tp = ((y > UMBRAL) & (pred > UMBRAL)).sum()
    return {"modelo": nombre,
            "MAE": round(float(np.abs(y - pred).mean()), 3),
            "RMSE": round(float(np.sqrt(((y - pred) ** 2).mean())), 3),
            "detecta_fuera_spec_recall": round(float(tp / max((y > UMBRAL).sum(), 1)), 3),
            "detecta_fuera_spec_precision": round(float(tp / max((pred > UMBRAL).sum(), 1)), 3)}


def entrenar(Xs, Xl, d, tr, va, semilla, epocas=60, paciencia=10):
    torch.manual_seed(semilla); np.random.seed(semilla)
    modelo = Sensor(Xs.shape[2], Xl.shape[1])
    opt = torch.optim.Adam(modelo.parameters(), lr=1e-3, weight_decay=1e-4)
    perdida = nn.L1Loss()
    Xs, Xl, d = map(torch.from_numpy, (Xs, Xl, d))
    tr_i, va_i = np.where(tr)[0], np.where(va)[0]
    mejor, estado, sin_mejora = np.inf, None, 0
    for _ in range(epocas):
        modelo.train()
        for lote in np.array_split(np.random.permutation(tr_i), max(len(tr_i) // 64, 1)):
            opt.zero_grad()
            l = perdida(modelo(Xs[lote], Xl[lote]), d[lote])
            l.backward(); nn.utils.clip_grad_norm_(modelo.parameters(), 1.0); opt.step()
        modelo.eval()
        with torch.no_grad():
            v = perdida(modelo(Xs[va_i], Xl[va_i]), d[va_i]).item()
        if v < mejor - 1e-4:
            mejor, estado, sin_mejora = v, {k: t.clone() for k, t in modelo.state_dict().items()}, 0
        else:
            sin_mejora += 1
            if sin_mejora >= paciencia:
                break
    modelo.load_state_dict(estado)
    return modelo


def main():
    REPORTS.mkdir(exist_ok=True)
    horas, arr, proceso = serie_minutal()
    h = pd.read_csv(HORARIA, index_col="date", parse_dates=True).reindex(horas)
    y = h[OBJ].to_numpy(np.float32)
    n = len(horas)

    # Ventanas de VENTANA_H horas terminando en la hora t -> [n, VENTANA_H*60, variables]
    seq = np.full((n, VENTANA_H * PASOS_H, arr.shape[2]), np.nan, np.float32)
    for k in range(VENTANA_H):
        seq[k:, (VENTANA_H - 1 - k) * PASOS_H:(VENTANA_H - k) * PASOS_H] = arr[: n - k]
    completa = ~np.isnan(seq).any(axis=(1, 2))

    t = pd.Series(horas)
    en_tr = (t < CORTE_VAL).to_numpy()
    en_va = ((t >= CORTE_VAL) & (t < CORTE)).to_numpy()
    en_te = (t >= CORTE).to_numpy()

    # Normalización con estadísticas solo de entrenamiento
    mu = np.nanmean(arr[en_tr], axis=(0, 1)); sd = np.nanstd(arr[en_tr], axis=(0, 1)) + 1e-6
    seq_n = np.nan_to_num((seq - mu) / sd)

    resultados = {}
    for nombre, retraso in [("lab_retraso_1h", 1), ("lab_retraso_2h", 2)]:
        lab_cols = []
        for c in LAB:
            for k in range(retraso, retraso + 3):
                lab_cols.append(h[c].shift(k).rename(f"{c} t-{k}"))
        L = pd.concat(lab_cols, axis=1).to_numpy(np.float32)
        base = h[OBJ].shift(retraso).to_numpy(np.float32)
        ok = completa & ~np.isnan(y) & ~np.isnan(L).any(axis=1) & ~np.isnan(base)
        lmu, lsd = L[en_tr & ok].mean(0), L[en_tr & ok].std(0) + 1e-6
        Ln = np.nan_to_num((L - lmu) / lsd).astype(np.float32)
        d = np.nan_to_num(y - base).astype(np.float32)

        preds = []
        for s in SEMILLAS:
            m = entrenar(seq_n, Ln, d, en_tr & ok, en_va & ok, s)
            with torch.no_grad():
                te_i = np.where(en_te & ok)[0]
                preds.append(m(torch.from_numpy(seq_n[te_i]), torch.from_numpy(Ln[te_i])).numpy())
            print(f"{nombre}: semilla {s} lista")
        te_i = np.where(en_te & ok)[0]
        pred_lstm = pd.Series(np.mean(preds, axis=0) + base[te_i], index=horas[te_i], name="pred")
        pred_lstm.to_csv(REPORTS / f"pred_lstm_{nombre}.csv")

        # Comparación sobre las MISMAS horas para los tres
        gbm = pd.read_csv(REPORTS / f"pred_gbm_{nombre}.csv", index_col=0, parse_dates=True)["pred"]
        comunes = pred_lstm.index.intersection(gbm.index)
        yy = pd.Series(y, index=horas)[comunes]
        ultimo = pd.Series(base, index=horas)[comunes]
        mezcla = (pred_lstm[comunes] + gbm[comunes]) / 2
        filas = [metricas(yy, pred_lstm[comunes], "lstm"),
                 metricas(yy, gbm[comunes], "gradient_boosting"),
                 metricas(yy, mezcla, "promedio_lstm_y_gbm"),
                 metricas(yy, ultimo, "ultimo_resultado_lab")]
        resultados[nombre] = {"horas_prueba": int(len(comunes)), "comparacion": filas}
        print(pd.DataFrame(filas).to_string(index=False))

        if nombre == "lab_retraso_2h":
            fig, ax = plt.subplots(figsize=(12, 4.5))
            v = slice("2017-08-20", "2017-08-27")
            ax.plot(yy[v], color="black", lw=1.6, label="Laboratorio (real)")
            ax.plot(pred_lstm[comunes][v], color="#8e44ad", lw=1.4, label="LSTM (serie minuto a minuto)")
            ax.plot(gbm[comunes][v], color="#1f77b4", lw=1.1, alpha=0.8, label="Gradient boosting (promedios horarios)")
            ax.plot(ultimo[v], color="#999", lw=1, ls="--", label="Último resultado de lab (2 h de atraso)")
            ax.axhline(UMBRAL, color="#c0392b", lw=0.8, ls=":", label=f"Umbral ilustrativo {UMBRAL}%")
            ax.set_ylabel("% sílice en concentrado"); ax.legend(loc="upper left", fontsize=8)
            ax.set_title("Una semana de prueba: LSTM frente a gradient boosting")
            fig.tight_layout(); fig.savefig(REPORTS / "prediccion_semana_lstm.png", dpi=130)

    (REPORTS / "metricas_lstm.json").write_text(json.dumps(resultados, indent=2, ensure_ascii=False), encoding="utf-8")


if __name__ == "__main__":
    main()
