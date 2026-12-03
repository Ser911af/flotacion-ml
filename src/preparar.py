"""Convierte el CSV crudo (una fila cada 20 s) en una tabla horaria.

Por cada variable de proceso guarda el promedio y la desviación dentro de la hora.
Las variables de laboratorio (alimentación y concentrado) quedan con su valor horario.
"""
from pathlib import Path
import pandas as pd

RAW = Path("data/raw/MiningProcess_Flotation_Plant_Database.csv")
OUT = Path("data/flotacion_horaria.csv")

LAB = ["% Iron Feed", "% Silica Feed", "% Iron Concentrate", "% Silica Concentrate"]


def main():
    df = pd.read_csv(RAW, decimal=",", parse_dates=["date"]).drop_duplicates()
    proceso = [c for c in df.columns if c not in LAB + ["date"]]
    g = df.groupby("date")
    media = g[proceso].mean()
    desv = g[proceso].std().add_suffix(" std")
    lab = g[LAB].mean()
    h = pd.concat([media, desv, lab], axis=1).asfreq("h")  # deja los huecos como filas vacías
    h.to_csv(OUT)
    print(f"{OUT}: {h.shape[0]} horas, {h['% Silica Concentrate'].notna().sum()} con dato")


if __name__ == "__main__":
    main()
