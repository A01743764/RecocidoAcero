# rECOCIDOaCERO — análisis y optimización de recocido

Proyecto académico de Ternium. El modelo térmico anterior `difusiondecalor_R1.py` se conserva **sin cambios**.

## R3 · Preparación del predictor de recocido

1. Ejecuta `notebooks/r3/01_Caracterizacion_Fisica.ipynb` en una carpeta local que contenga el Excel R3 autorizado.
2. Ejecuta `notebooks/r3/02_EDA_PCA.ipynb` en la misma carpeta. Utiliza el CSV de cargas del paso 01 y congela los bloques cronológicos, las entradas y el PCA.
3. Copia `src/pgml_r3.py` a la carpeta autorizada junto a `notebooks/r3/03_PGML.ipynb` y ejecuta el notebook 03. Lee `01_Cargas_PGML.csv`, `01_Rollos_Fisicos.csv` y `02_Preparacion_PGML.json`. Compara la mediana, Ridge, Random Forest y XGBoost en CPU y reserva el bloque cronológico de prueba para el predictor elegido.

4. Copia `src/robustez_r3.py` junto a `notebooks/r3/04_Validacion_Robustez.ipynb` en la carpeta autorizada. Ejecuta el notebook 04 con los insumos anteriores, el notebook 01 y `03_Resultados_PGML/predictor.joblib` y `03_Resultados_PGML/03_Modelo_PGML.json`. Carga únicamente notebooks y modelos de origen confiable.

5. Copia `src/optimizacion_r3.py` y ejecuta `notebooks/r3/05_Optimizacion.ipynb` en la misma carpeta autorizada. Conserva los módulos y archivos de 01–03. Del notebook 04 necesita `04_Validacion_Robustez.json`, `candidatos_factibles.csv` y `bootstrap_dias.npz` en `04_Resultados_Robustez/`.

El notebook 05 reproduce los intercambios de 04 y compara búsqueda local de mejor mejora con una referencia de un pase. Parte de la misma composición en ambos escenarios. B exige masa máxima en la base solo para las dos cargas resultantes de cada movimiento. Los resultados quedan localmente en `05_Resultados_Optimizacion/` con estados, historial, auditorías, predicciones, bootstrap, gráficas y síntesis. Para regenerar el HTML después de guardar el notebook ejecutado, usa `jupyter nbconvert --to html 05_Optimizacion.ipynb`.

El notebook 04 enumera intercambios uno a uno y recalcula las composiciones con las funciones geométricas de 01. Separa los filtros de factibilidad, los cinco vecinos históricos y la estabilidad del ahorro predicho con bootstrap de días de entrenamiento. Escribe las tablas, las gráficas, la síntesis y los remuestreos en `04_Resultados_Robustez/`. Para exportar el HTML después de guardar el notebook ejecutado, usa `jupyter nbconvert --to html 04_Validacion_Robustez.ipynb`.

El notebook 03 crea `03_Resultados_PGML/` con el predictor, la configuración de inferencia, métricas, predicciones y residuos por carga, importancia por permutación y cinco figuras. La síntesis para informe se guarda en la misma carpeta. Para regenerar un HTML después de guardar el notebook con salidas, usa `jupyter nbconvert --to html 03_PGML.ipynb`.

Para evaluar una propuesta, aplica `caracterizar_rollos` y `agregar_cargas` del notebook 01. Carga el artefacto local de origen confiable con `joblib.load("03_Resultados_PGML/predictor.joblib")` y llama a `predecir_cargas(artefacto, descriptores)` de `pgml_r3.py`. La función utiliza las columnas de `agregar_cargas` y devuelve tiempos en horas. El JSON del modelo documenta las versiones verificadas del entorno.


Instala las dependencias de `requirements.txt`. Para trabajar con un kernel cuyo directorio coincide con el del notebook, usa copias de los notebooks dentro de la carpeta autorizada. Consulta [el contrato de datos](docs/r3_datos.md) para identificar los insumos.

## Estado del proyecto
- **Etapa 1 (en revisión):** depuración conservadora de aceros CS, correlaciones, PCA y regresión múltiple.
- **Etapa 2 (pendiente):** auditoría independiente de resultados de regresión.
- **Etapa 3 (piloto):** recocido simulado sobre configuraciones históricas comparables.
- **Etapa 4 (pendiente):** auditoría del optimizador y comparación con referencia.
- **Etapa final:** integrar validación física y calidad; *no* seleccionar modelos usando el conjunto de prueba.

## Ejecutar etapa 1 (en tu computadora o Colab)
```bash
pip install -r requirements.txt
python -m src.analisis_cs --dep "data/raw/Recocido -Tec-dep(1).xlsx" --original "data/raw/Recocido -Tec.xlsx" --salida "results/etapa1"
pytest -q
```

O abre `notebooks/01_PCA_correlaciones_regresion_CS.ipynb` y coloca los dos Excel **localmente** en `data/raw/`. La base original es opcional para ejecutar, **pero obligatoria para afirmar que las cargas son exclusivamente CS**. Sin ella el subconjunto contiene *filas CS*, no necesariamente *cargas solo CS*.

## Comparar cargas solo CS y mixtas CS–MS

```bash
python -m src.analisis_composicion --original "data/raw/Recocido -Tec.xlsx" --salida "results/composicion"
```

El Excel original aporta la familia de cada posición. El módulo resume el tiempo neto por composición y por secuencia de abajo hacia arriba. Compara cargas solo CS con mixtas CS–MS mediante regresiones OLS con intervalos de confianza HC3. A1 estima la diferencia de medias. A3 ajusta por geometría y mes. S1 agrega el horno. Los R² y MAE de este análisis describen el ajuste sobre la muestra. Los intervalos cuantifican incertidumbre de asociaciones observacionales y las secuencias con pocas cargas se mantienen como resultados descriptivos.

Los archivos Excel contienen información de planta: **no subir datos industriales, CSV individuales, archivos con identificadores de carga, ni resultados derivados sin autorización de Ternium**. El repositorio es público. `results/` y `data/` están ignorados por Git; las gráficas pueden exportarse para entrega controlada previa revisión.

## Reproducir el recocido simulado

Después de ejecutar etapa 1 con ambos Excel, usa sus salidas locales:

```bash
python -m src.recocido_simulado --etapa1 results/etapa1 --salida results/recocido --semilla 42 --pasos 100 --repeticiones 20 --tolerancia-peso 0.05
```

El piloto minimiza el tiempo predicho por la regresión de geometría entre las cargas de prueba de etapa 1. La referencia predeterminada tiene el número de rollos más frecuente y el peso más cercano a la mediana de ese grupo. Puedes elegir otra con `--referencia`. Las candidatas tienen el mismo número de rollos y un peso dentro de ±5 % por defecto. Esta tolerancia es un criterio exploratorio de comparación.

Cada paso propone al azar otra carga candidata. El algoritmo acepta mejoras y puede aceptar aumentos de tiempo predicho con probabilidad `exp(-aumento / temperatura)`. La temperatura del algoritmo baja geométricamente de 30 a 0,3 en la escala de minutos del objetivo. La búsqueda exhaustiva calcula el mínimo predicho dentro del mismo conjunto.

`resumen.json` compara la referencia, el mejor recocido y el mínimo exhaustivo. `corridas.csv` resume cada semilla, `trazas.csv` registra cada movimiento y `candidatas_PRIVADAS.csv` identifica las configuraciones evaluadas. El tiempo real de cada candidata es una observación histórica. La diferencia predicha describe el objetivo del piloto y su interpretación depende del error del modelo, la comparabilidad de cargas y la validación de calidad.

## Qué representa una observación
Cada fila del Excel depurado es un registro de bobina y puede repetirse por mediciones de laboratorio. Se deduplica por `RH- Carga` + `RH- Posicion`, verificando que los atributos repetidos no discrepen. Una fila en la tabla modelada representa **una carga**. La variable objetivo es `RH-Tiempo Neto carga`, en minutos (no `RH-Tiempo STD Carga` ni eficiencia).

Se conserva el peso de carga registrado por planta, sin recomponerlo como suma de filas CS. Se usan promedios geométricos de las posiciones distintas. Las temperaturas se mantienen en °F; los tiempos en minutos. La regla simple de inclusión para el modelo es: valores disponibles y físicamente positivos, con tiempo de saturación no negativo. Los tiempos largos plausibles **no se eliminan automáticamente**.

## Advertencias científicas
- **PCA y correlación no son optimización** ni demuestran causalidad.
- El tiempo de saturación es parte del ciclo: el modelo que lo incluye es **retrospectivo/explicativo**, no una política prospectiva validada.
- El modelo de solo geometría permite comparar sin condiciones de operación pos-tratamiento.
- Los resultados son asociaciones observacionales. Sin propiedades mecánicas y restricciones físicas no se garantiza calidad.
- Reportar `R²`, MAE, RMSE **en prueba** y validación cruzada solo sobre entrenamiento; comparar contra referencia mediana. No optimizar para subir `R²` de prueba.
- Referirse a `docs/auditoria_etapa1.md` para revisión independiente y criterios de aceptación.

## Organización
- `difusiondecalor_R1.py`: simulación térmica ya existente, intacta.
- `src/analisis_cs.py`: flujo reproducible y control de calidad.
- `src/analisis_composicion.py`: auditoría de la base original y comparación de composiciones y secuencias.
- `notebooks/01_PCA_correlaciones_regresion_CS.ipynb`: explicación del análisis y ejecución.
- `tests/`: verificaciones con datos **sintéticos**, no de planta.
- `docs/`: metodología y auditoría.
