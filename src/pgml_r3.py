"""Transformación e inferencia del predictor por carga de R3."""

import numpy as np
import pandas as pd


def transformar_cargas(descriptores, variables, pca=None):
    """Selecciona atributos de agregar_cargas del notebook 01 y aplica el PCA congelado."""
    if not isinstance(descriptores, pd.DataFrame):
        raise TypeError("Los descriptores deben formar un DataFrame, con una fila por carga.")
    if descriptores.columns.has_duplicates:
        raise ValueError("Los descriptores contienen columnas duplicadas.")
    faltantes = [variable for variable in variables if variable not in descriptores]
    if faltantes:
        raise ValueError(f"Faltan descriptores requeridos: {faltantes}")
    entradas = descriptores.loc[:, variables].astype(float)
    if not np.isfinite(entradas.to_numpy()).all():
        raise ValueError("Los descriptores requeridos contienen ausencias o valores no finitos.")
    if pca is None:
        return entradas
    estandarizadas = (entradas.to_numpy() - pca["media"]) / pca["escala"]
    return pd.DataFrame(
        estandarizadas @ np.asarray(pca["componentes_seleccionadas"]).T,
        columns=pca["nombres_componentes"],
        index=descriptores.index,
    )


def predecir_cargas(artefacto, descriptores):
    """Devuelve tiempos netos predichos en horas, con el índice de las cargas recibidas."""
    matriz = transformar_cargas(descriptores, artefacto["variables_originales"], artefacto["pca"])
    predicciones = artefacto["estimador"].predict(matriz)
    return pd.Series(predicciones, index=descriptores.index, name="tiempo_predicho_h")
