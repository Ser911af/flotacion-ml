# Datos: planta de flotación (Kaggle)

- **Fuente:** Kaggle `edumagalhaes/quality-prediction-in-a-mining-process`. Datos reales de una planta de flotación de mineral de hierro, marzo a septiembre de 2017. Revisar la licencia en Kaggle antes de redistribuir: **no se suben los datos al repo**.
- **Descarga:** `python -c "import kagglehub; print(kagglehub.dataset_download('edumagalhaes/quality-prediction-in-a-mining-process'))"`, luego copiar el CSV a `data/raw/`.
- **Archivo:** 737.453 filas × 24 columnas, 184 MB. **Decimales con coma** (`decimal=','`). 1.171 filas duplicadas.

## Estructura
- **Una fila cada 20 s** (180 por hora), pero la columna `date` solo trae la hora.
- **Variables de proceso (cambian cada 20 s):** flujo de almidón (depresor), flujo de amina (colector), flujo, pH y densidad de la pulpa, y flujo de aire y nivel de las 7 columnas de flotación.
- **Laboratorio (un valor por hora):** % hierro y % sílice en la alimentación; % hierro y % sílice en el concentrado.
- **Objetivo:** `% Silica Concentrate` (impureza; menos es mejor).
- **Hueco:** 318 horas faltantes entre el 16 y el 29 de marzo. Quedan 4.097 horas con dato.

## Trampas
- **`% Iron Concentrate` no se puede usar como entrada.** Sale del mismo análisis de laboratorio que la sílice, a la misma hora (correlación −0,80). Usarla es hacer trampa.
- Dentro de algunas horas la sílice varía (~8 %): parece interpolada. Trabajar a nivel horario.
- Hay que separar entrenamiento y prueba **por tiempo**, nunca al azar, o el modelo "ve el futuro".

## Primeras cifras (por hora)
- Sílice: promedio 2,33 %, rango 0,6 a 5,5 %.
- Error absoluto medio (MAE) usando siempre el promedio: **0,92**. Usando "igual que la hora anterior": **0,46**. **El modelo tiene que ganarle a 0,46.**
- 25 % de las horas por encima de 3 % de sílice (umbral ilustrativo, no es una especificación real de la planta).
- Correlaciones individuales débiles (aire de las columnas 1 a 3 −0,22; amina +0,17): la señal está en combinaciones y en la historia reciente, no en una sola variable.
