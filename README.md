# Sensor virtual de sílice en una planta de flotación

**Decisión que apoya:** el laboratorio entrega el % de sílice del concentrado con horas de atraso. ¿Puede un modelo estimarlo antes, para que el operador corrija a tiempo?

**Datos:** planta real de flotación de mineral de hierro, marzo a septiembre de 2017 (Kaggle). Ver [DATOS.md](DATOS.md).

## Resultado

Prueba con agosto y septiembre (960 horas que ningún modelo vio). MAE es el error promedio en puntos de sílice; menos es mejor.

| Modelo | Lab con 1 h de atraso | Lab con 2 h de atraso |
|---|---|---|
| Repetir el último resultado de laboratorio (lo que hace hoy el operador) | 0,414 | 0,542 |
| Gradient boosting (promedios horarios) | 0,404 | 0,529 |
| LSTM (serie minuto a minuto, 3 semillas) | 0,407 | 0,538 |
| Promedio de los dos modelos | **0,403** | **0,528** |

**Conclusiones**
1. **Los modelos mejoran solo 2 a 3 %** sobre repetir el último resultado de laboratorio. La red neuronal, aun viendo el proceso minuto a minuto, no supera al gradient boosting. En estos datos, las variables de proceso explican poco de la sílice más allá de su propia historia.
2. **Reducir el atraso del laboratorio de 2 h a 1 h baja el error un 24 %** (0,542 → 0,414): unas diez veces más que el mejor modelo (2,6 %). Para esta planta, la inversión con más retorno es un análisis más rápido (o un analizador en línea), no un modelo más sofisticado.
3. **Se excluyó a propósito el % de hierro del concentrado.** Sale del mismo análisis de laboratorio que la sílice; usarlo como entrada da resultados casi perfectos que no se pueden reproducir en la planta.

## Cómo correrlo

```bash
python -m venv .venv
.venv/Scripts/python -m pip install torch pandas scikit-learn matplotlib   # en Mac: .venv/bin/python
# descargar los datos (ver DATOS.md) a data/raw/
.venv/Scripts/python src/preparar.py
.venv/Scripts/python src/entrenar_gbm.py
.venv/Scripts/python src/entrenar_lstm.py
```

Resultados en `reports/`: métricas en JSON, gráficas de una semana de prueba y `donde_esta_el_valor.png` (`src/grafica_valor.py`).

**En Mac con chip Apple:** PyTorch puede usar la GPU con `device="mps"` (pendiente de agregar a `entrenar_lstm.py`). Para este modelo pequeño la CPU basta.
