# Contrato de datos de R3

Utiliza una carpeta local autorizada para el Excel de recocido, los CSV, el manifiesto de partición y los artefactos de evaluación. Las copias públicas de los notebooks tienen las celdas de salida vacías.

| Entrada | Contenido esperado |
|---|---|
| Excel R3 | Hojas `Rollos depurados` y `Cargas`, encabezados en fila 5 |
| `01_Rollos_Fisicos.csv` | `id_carga`, `id_rollo`, `posicion`, `familia`, `grado`, `fecha_rh`, masa y descriptores físicos |
| `01_Cargas_PGML.csv` | Identificador textual, fecha, práctica, agregados industriales, descriptores físicos, objetivo `tiempo_neto_h` y marcas de diagnóstico |
| `02_Preparacion_PGML.json` | SHA-256 del CSV, IDs por bloque cronológico, listas Industrial/PGML/PCA y parámetros del PCA ajustado en entrenamiento |

El notebook 01 genera los CSV. El notebook 02 produce el manifiesto para reproducir la selección de entradas y el PCA. Los nombres y unidades de las columnas están definidos en el código de ambos notebooks.

El identificador de carga sirve para cruces y trazabilidad. La fecha delimita los bloques. La práctica y las familias se conservan como metadatos. Las marcas de diagnóstico y el tiempo observado se reservan para evaluación.
