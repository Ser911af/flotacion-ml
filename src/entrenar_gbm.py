"""Sensor virtual de sílice con gradient boosting.

Escenario: al cierre de la hora t la planta conoce sus variables de proceso hasta t,
pero el laboratorio entrega los análisis con RETRASO horas de atraso. El modelo predice
la sílice del concentrado de la hora t. Se compara contra "repetir el último resultado
de laboratorio conocido", que es lo que hace hoy un operador sin sensor virtual.

Uso: python src/entrenar_gbm.py
"""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.inspection import permutation_importance
from sklearn.metrics import mean_absolute_error, mean_squared_error, precision_score, recall_score

DATA = Path("data/flotacion_horaria.csv")
REPORTS = Path("reports")
OBJ = "% Silica Concentrate"
LAB = ["% Iron Feed", "% Silica Feed", "% Iron Concentrate", "% Silica Concentrate"]
CORTE = "2017-08-01"     # entrenamiento antes, prueba desde aquí (por tiempo, nunca al azar)
UMBRAL = 3.0             # % sílice ilustrativo para "fuera de especificación"


def construir(h: pd.DataFrame, retraso: int | None) -> pd.DataFrame:
    """Variables disponibles al cierre de la hora t. retraso=None: sin laboratorio."""
    proceso = [c for c in h.columns if c not in LAB]
    medias = [c for c in proceso if not c.endswith(" std")]
    X = h[proceso].copy()
    for k in (1, 2, 3):
        X = X.join(h[medias].shift(k).add_suffix(f" t-{k}"))
    for c in medias:
        X[f"{c} media6h"] = h[c].rolling(6, min_periods=3).mean()
    if retraso is not None:
        for c in LAB:  # el laboratorio también mide la alimentación: llega con el mismo retraso
            for k in range(retraso, retraso + 3):
                X[f"{c} lab t-{k}"] = h[c].shift(k)
        X["sílice lab media6h"] = h[OBJ].shift(retraso).rolling(6, min_periods=3).mean()
    return X


def metricas(y, pred, nombre):
    return {
        "modelo": nombre,
        "MAE": round(mean_absolute_error(y, pred), 3),
        "RMSE": round(mean_squared_error(y, pred) ** 0.5, 3),
        "detecta_fuera_spec_recall": round(recall_score(y > UMBRAL, pred > UMBRAL), 3),
        "detecta_fuera_spec_precision": round(precision_score(y > UMBRAL, pred > UMBRAL, zero_division=0), 3),
    }


def main():
    h = pd.read_csv(DATA, index_col="date", parse_dates=True)
    y = h[OBJ]
    REPORTS.mkdir(exist_ok=True)
    resultados = {}
    for nombre, retraso in [("solo_proceso", None), ("lab_retraso_1h", 1), ("lab_retraso_2h", 2)]:
        X = construir(h, retraso)
        ok = y.notna()
        tr = ok & (h.index < CORTE)
        te = ok & (h.index >= CORTE)
        # Con laboratorio: el modelo aprende el CAMBIO respecto al último resultado conocido
        # (parte de la persistencia y la corrige con lo que dicen las variables de proceso).
        base = y.shift(retraso) if retraso is not None else pd.Series(y[tr].mean(), index=y.index)
        if retraso is not None:
            tr = tr & base.notna(); te = te & base.notna()
        modelo = HistGradientBoostingRegressor(
            loss="absolute_error", learning_rate=0.03, max_iter=300, max_leaf_nodes=15,
            min_samples_leaf=60, l2_regularization=5.0, random_state=0)
        modelo.fit(X[tr], (y - base)[tr])
        pred = pd.Series(modelo.predict(X[te]), index=y[te].index) + base[te]

        pred.rename("pred").to_csv(REPORTS / f"pred_gbm_{nombre}.csv")
        filas = [metricas(y[te], pred, "gradient_boosting"),
                 metricas(y[te], np.full(te.sum(), y[tr].mean()), "promedio_historico")]
        if retraso is not None:
            ultimo = y.shift(retraso)[te]
            m = ultimo.notna()
            filas.append(metricas(y[te][m], ultimo[m], "ultimo_resultado_lab"))
        resultados[nombre] = {"horas_entrenamiento": int(tr.sum()), "horas_prueba": int(te.sum()), "comparacion": filas}

        if nombre == "lab_retraso_2h":
            imp = permutation_importance(modelo, X[te], (y - base)[te], n_repeats=5, random_state=0,
                                         scoring="neg_mean_absolute_error")
            top = pd.Series(imp.importances_mean, index=X.columns).sort_values(ascending=False).head(12)
            resultados[nombre]["importancia_top"] = top.round(4).to_dict()

            fig, ax = plt.subplots(figsize=(12, 4.5))
            ventana = slice("2017-08-20", "2017-08-27")
            ax.plot(y[te][ventana], color="black", lw=1.6, label="Laboratorio (real)")
            ax.plot(pred[ventana], color="#1f77b4", lw=1.4, label="Sensor virtual (gradient boosting)")
            ax.plot(ultimo[ventana], color="#999", lw=1, ls="--", label="Último resultado de lab (2 h de atraso)")
            ax.axhline(UMBRAL, color="#c0392b", lw=0.8, ls=":", label=f"Umbral ilustrativo {UMBRAL}%")
            ax.set_ylabel("% sílice en concentrado"); ax.legend(loc="upper left", fontsize=8)
            ax.set_title("Una semana de prueba (datos que el modelo no vio)")
            fig.tight_layout(); fig.savefig(REPORTS / "prediccion_semana.png", dpi=130)

    (REPORTS / "metricas_gbm.json").write_text(json.dumps(resultados, indent=2, ensure_ascii=False), encoding="utf-8")
    for k, v in resultados.items():
        print(f"\n== {k} (entrena {v['horas_entrenamiento']} h, prueba {v['horas_prueba']} h)")
        print(pd.DataFrame(v["comparacion"]).to_string(index=False))
    print("\nImportancia (retraso 2h):")
    for k, v in resultados["lab_retraso_2h"]["importancia_top"].items():
        print(f"  {v:.4f}  {k}")


if __name__ == "__main__":
    main()
