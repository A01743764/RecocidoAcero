"""Intercambios individuales, respaldo histórico y estabilidad para R3."""

import ast
import itertools
import json
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.spatial.distance import cdist
from sklearn.base import clone

from pgml_r3 import predecir_cargas


def cargar_geometria_01(ruta):
    """Reutiliza las funciones puras y las constantes nominales del notebook 01."""
    funciones = {"validar", "caracterizar_rollos", "agregar_cargas"}
    constantes = {"DENSIDAD_KG_M3", "DIAMETRO_INTERIOR_M", "DIAMETRO_MAX_REF_M"}
    notebook = json.loads(Path(ruta).read_text(encoding="utf-8-sig"))
    nodos, encontrados = [], set()
    for celda in notebook["cells"]:
        if celda["cell_type"] != "code":
            continue
        for nodo in ast.parse("".join(celda["source"])).body:
            if isinstance(nodo, ast.Assign) and len(nodo.targets) == 1:
                destino = nodo.targets[0]
                if isinstance(destino, ast.Name) and destino.id in constantes:
                    ast.literal_eval(nodo.value)
                    nodos.append(nodo)
                    encontrados.add(destino.id)
            if isinstance(nodo, ast.FunctionDef) and nodo.name in funciones:
                nodos.append(nodo)
                encontrados.add(nodo.name)
    if encontrados != funciones | constantes:
        raise ValueError("El notebook 01 no expone todas las funciones y constantes esperadas.")
    ambito = {"np": np, "pd": pd}
    exec(compile(ast.Module(body=nodos, type_ignores=[]), str(ruta), "exec"), ambito)
    return ambito


def caracterizar_composiciones(rollos, geometria):
    """Recalcula la geometría y agrega cada composición, incluido el salto de diámetro."""
    fisicos = geometria["caracterizar_rollos"](rollos).sort_values(["id_carga", "posicion"])
    descriptores = geometria["agregar_cargas"](fisicos).set_index("id_carga")
    saltos = fisicos.groupby("id_carga")["diametro_exterior_m"].diff().abs()
    descriptores["salto_diametro_max_m"] = saltos.groupby(fisicos["id_carga"]).max()
    return fisicos, descriptores


def generar_intercambios(rollos, parejas):
    """Materializa los 16 cruces por par y mantiene IDs y fechas de procedencia."""
    grupos = {k: g.sort_values("posicion") for k, g in rollos.groupby("id_carga")}
    registros, propuestas = [], []
    for a, b in parejas:
        a0, b0 = grupos[a], grupos[b]
        for i, j in itertools.product(range(len(a0)), range(len(b0))):
            cod = f"I{len(registros)+1:05d}"
            ia, ib = cod + "A", cod + "B"
            a1 = pd.concat([a0.iloc[:i], b0.iloc[[j]], a0.iloc[i+1:]]).copy()
            b1 = pd.concat([b0.iloc[:j], a0.iloc[[i]], b0.iloc[j+1:]]).copy()
            for destino, original, clave in ((a1, a0, ia), (b1, b0, ib)):
                destino["posicion"] = original["posicion"].to_numpy()
                destino["id_carga"] = clave
            registros.append({
                "intercambio": cod, "carga_a": a, "carga_b": b, "propuesta_a": ia,
                "propuesta_b": ib, "posicion_a": int(a0.iloc[i]["posicion"]),
                "posicion_b": int(b0.iloc[j]["posicion"]), "rollo_a": a0.iloc[i]["id_rollo"],
                "rollo_b": b0.iloc[j]["id_rollo"],
            })
            propuestas.extend((a1, b1))
    return pd.DataFrame(registros), pd.concat(propuestas, ignore_index=True)


def ajustar_respaldo(referencia, columnas, k=5, percentil=.95):
    """Ajusta la distancia y su umbral dejando fuera a cada referencia de sus vecinos."""
    invariables = referencia[columnas].nunique()
    activas = invariables.index[invariables.gt(1)].tolist()
    descartadas = invariables.index[invariables.le(1)].tolist()
    x = referencia[activas]
    if len(x) <= k or not activas or not np.isfinite(x).all().all():
        raise ValueError("Referencia histórica insuficiente o con datos incompletos.")
    media, escala = x.mean(), x.std(ddof=0)
    z = ((x - media) / escala).to_numpy()
    d = cdist(z, z)
    np.fill_diagonal(d, np.inf)
    quinto = np.partition(d, k-1, axis=1)[:, k-1]
    return {"columnas": activas, "constantes": descartadas, "media": media, "escala": escala,
            "z": z, "k": k, "percentil": percentil, "umbral": float(np.quantile(quinto, percentil))}


def distancia_vecinos(descriptores, respaldo):
    """Devuelve la distancia al k-ésimo vecino de desarrollo."""
    x = descriptores[respaldo["columnas"]]
    z = ((x - respaldo["media"]) / respaldo["escala"]).to_numpy()
    d = cdist(z, respaldo["z"])
    i = respaldo["k"] - 1
    return np.partition(d, i, axis=1)[:, i]


def evaluar_restricciones(candidatos, rollos, propuestas, originales, nuevas, envolvente,
                           practica, ventana_h, diametro_limite, respaldo):
    """Registra cada restricción para ambas cargas y deja trazabilidad del filtro."""
    comp = {k: g for k, g in rollos.groupby("id_carga")}
    pro = {k: g for k, g in propuestas.groupby("id_carga")}
    salida = candidatos.copy()
    inicial_a = originales.loc[salida["carga_a"]].reset_index(drop=True)
    inicial_b = originales.loc[salida["carga_b"]].reset_index(drop=True)
    a = nuevas.loc[salida["propuesta_a"]].reset_index(drop=True)
    b = nuevas.loc[salida["propuesta_b"]].reset_index(drop=True)
    reglas = []
    for fila in salida.itertuples(index=False):
        antes = pd.concat([comp[fila.carga_a], comp[fila.carga_b]])
        despues = pd.concat([pro[fila.propuesta_a], pro[fila.propuesta_b]])
        fechas = despues["fecha_origen_rh"]
        reglas.append({
            "conservacion_rollos": Counter(antes["id_rollo"]) == Counter(despues["id_rollo"]),
            "sin_duplicados": despues["id_rollo"].is_unique,
            "masa_combinada": np.isclose(antes["masa_kg"].sum(), despues["masa_kg"].sum(), atol=1e-8, rtol=0),
            "cuatro_rollos": len(pro[fila.propuesta_a]) == len(pro[fila.propuesta_b]) == 4,
            "familia_practica": set(despues["familia"]) == {"CS"} and set(despues["practica"]) == {practica},
            "ventana_temporal": (fechas.max()-fechas.min()) <= pd.Timedelta(hours=ventana_h),
        })
    salida = pd.concat([salida, pd.DataFrame(reglas)], axis=1)
    salida["masa_cada_carga"] = a["masa_total_kg"].between(*envolvente["masa_total_kg"]) & b["masa_total_kg"].between(*envolvente["masa_total_kg"])
    salida["altura_cada_carga"] = a["altura_acero_mm"].between(*envolvente["altura_acero_mm"]) & b["altura_acero_mm"].between(*envolvente["altura_acero_mm"])
    salida["geometria"] = (
        a["diametro_max_m"].le(diametro_limite) & b["diametro_max_m"].le(diametro_limite)
        & a["salto_diametro_max_m"].le(envolvente["salto_diametro_max_m"][1] + 1e-12)
        & b["salto_diametro_max_m"].le(envolvente["salto_diametro_max_m"][1] + 1e-12)
    )
    for nombre, datos in (("original_a", inicial_a), ("original_b", inicial_b),
                          ("propuesta_a", a), ("propuesta_b", b)):
        salida["d5_" + nombre] = distancia_vecinos(datos, respaldo)
    umbral = respaldo["umbral"]
    salida["respaldo_propuestas"] = salida[["d5_propuesta_a", "d5_propuesta_b"]].le(umbral).all(axis=1)
    salida["respaldo_originales"] = salida[["d5_original_a", "d5_original_b"]].le(umbral).all(axis=1)
    filtros = ["conservacion_rollos", "sin_duplicados", "masa_combinada", "cuatro_rollos",
               "familia_practica", "ventana_temporal", "masa_cada_carga", "altura_cada_carga",
               "geometria", "respaldo_propuestas"]
    salida["factible"] = salida[filtros].all(axis=1)
    return salida, filtros


def entradas_pareadas(candidatos, originales, nuevas):
    """Entrega descriptores en orden A, B, A' y B'."""
    return [tabla.loc[candidatos[col]].reset_index(drop=True) for tabla, col in
            ((originales, "carga_a"), (originales, "carga_b"), (nuevas, "propuesta_a"), (nuevas, "propuesta_b"))]


def calcular_ahorros(artefacto, entradas):
    """Predice el par completo con el mismo modelo y devuelve el ahorro en horas."""
    a, b, ap, bp = [predecir_cargas(artefacto, x).to_numpy() for x in entradas]
    antes, despues = a + b, ap + bp
    if np.any(antes <= 0):
        raise ValueError("La predicción combinada de referencia debe ser positiva.")
    return pd.DataFrame({"t_a_h": a, "t_b_h": b, "t_ap_h": ap, "t_bp_h": bp,
                         "j_original_h": antes, "j_propuesto_h": despues,
                         "ahorro_h": antes - despues, "ahorro_pct": 100*(antes-despues)/antes})


def bootstrap_dias(artefacto, entrenamiento, entradas, n=200, semilla=42):
    """Muestrea días con reemplazo y conserva la dependencia de las cuatro predicciones."""
    dias = list(entrenamiento.groupby(entrenamiento["fecha_rh"].dt.normalize()).indices.values())
    rng = np.random.default_rng(semilla)
    variables = artefacto["variables_originales"]
    y = entrenamiento[artefacto["objetivo"]]
    x = entrenamiento[variables]
    matriz = np.empty((n, len(entradas[0])))
    if not matriz.shape[1]:
        return matriz
    lotes = pd.concat(entradas, ignore_index=True)
    for i in range(n):
        indices = np.concatenate([dias[d] for d in rng.integers(len(dias), size=len(dias))])
        modelo = clone(artefacto["estimador"]).fit(x.iloc[indices], y.iloc[indices])
        pred = predecir_cargas({**artefacto, "estimador": modelo}, lotes).to_numpy()
        a, b, ap, bp = np.split(pred, 4)
        matriz[i] = a + b - ap - bp
    return matriz
