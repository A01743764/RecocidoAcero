"""Búsqueda local de intercambios de un rollo entre cargas en R3."""

from itertools import combinations

import numpy as np
import pandas as pd
from sklearn.base import clone

from robustez_r3 import distancia_vecinos


def coeficientes_originales(pipeline):
    escala = pipeline.named_steps["standardscaler"]
    ridge = pipeline.named_steps["ridge"]
    beta = ridge.coef_ / escala.scale_
    return beta, float(ridge.intercept_ - beta @ escala.mean_)


def bootstrap_coeficientes(artefacto, entrenamiento, n, semilla):
    """Replica los días y ajustes de 04. Conserva los modelos para cotejar predicciones."""
    dias = list(entrenamiento.groupby(entrenamiento["fecha_rh"].dt.normalize()).indices.values())
    rng = np.random.default_rng(semilla)
    x = entrenamiento[artefacto["variables_originales"]]
    y = entrenamiento[artefacto["objetivo"]]
    ajustes = []
    for _ in range(n):
        idx = np.concatenate([dias[i] for i in rng.integers(len(dias), size=len(dias))])
        ajustes.append(clone(artefacto["estimador"]).fit(x.iloc[idx], y.iloc[idx]))
    return np.stack([coeficientes_originales(modelo)[0] for modelo in ajustes]), ajustes


def orden_masas(masas):
    """Devuelve rango de la base, indicador de masa mínima e inversiones. Acepta empates."""
    masas = np.asarray(masas)
    rango = 1 + (masas > masas[..., :1]).sum(axis=-1)
    minima = (masas[..., :1] <= masas).all(axis=-1)
    i, j = np.triu_indices(masas.shape[-1], k=1)
    inversiones = (masas[..., i] < masas[..., j]).sum(axis=-1)
    return rango, minima, inversiones


def clave_movimiento(m):
    return (-m["ahorro_h"], -m["p05_h"], m["a"], m["b"], m["i"], m["j"])


class MotorIntercambios:
    """Evalúa movimientos sobre un inventario inmutable indexado por rollo."""

    def __init__(self, catalogo, ids_cargas, variables, beta, intercepto, bootstrap, config, respaldo):
        self.datos = catalogo.reset_index(drop=True).copy()
        self.ids = np.asarray(ids_cargas, dtype=str)
        self.variables = variables
        self.beta, self.intercepto, self.bootstrap = beta, intercepto, bootstrap
        self.config, self.respaldo = config, respaldo
        self.tol = config["umbrales"]["tolerancia_numerica_h"]
        self.resolucion = config["umbrales"]["resolucion_h"]
        self.ventana = np.timedelta64(config["umbrales"]["ventana_h_experimental"], "h")
        self.fechas = self.datos["fecha_rh"].to_numpy(dtype="datetime64[ns]")
        self.familia = self.datos["familia"].to_numpy()
        self.practica = self.datos["practica"].to_numpy()
        self.grados = pd.factorize(self.datos["grado"])[0]
        self.valores = {v: self.datos[v].to_numpy(dtype=float) for v in
                        ("masa_kg", "ancho_mm", "espesor_mm", "lr2_m2", "lz2_m2", "va_m", "diametro_exterior_m")}
        self.pares = np.asarray(list(combinations(range(len(self.ids)), 2)), dtype=int)
        self.pos_i, self.pos_j = np.indices((4, 4)).reshape(2, -1)

    def describir(self, composiciones):
        """Agrega lotes en orden RH, con las mismas definiciones del notebook 01."""
        masa, ancho, espesor, lr, lz, va, diametro = [x[composiciones] for x in self.valores.values()]
        grados = np.sort(self.grados[composiciones], axis=1)
        rango, minima, inversiones = orden_masas(masa)
        datos = {
            "n_rollos": masa.shape[1], "masa_total_kg": masa.sum(1), "masa_max_kg": masa.max(1),
            "masa_media_kg": masa.mean(1), "masa_de_kg": masa.std(1), "altura_acero_mm": ancho.sum(1),
            "espesor_medio_mm": espesor.mean(1), "espesor_max_mm": espesor.max(1),
            "n_familias": 1, "n_grados": 1 + (np.diff(grados, axis=1) != 0).sum(1),
            "masa_base_kg": masa[:, 0], "masa_cima_kg": masa[:, -1],
            "lr2_base_m2": lr[:, 0], "lr2_cima_m2": lr[:, -1], "diametro_max_m": diametro.max(1),
            "salto_lr2_vecinos_m2": np.abs(np.diff(lr, axis=1)).mean(1),
            "salto_diametro_max_m": np.abs(np.diff(diametro, axis=1)).max(1),
            "rango_base": rango, "base_minima": minima, "inversiones_masa": inversiones,
        }
        for nombre, valor, unidad in (("lr2", lr, "m2"), ("lz2", lz, "m2"), ("va", va, "m")):
            datos[f"{nombre}_media_{unidad}"] = valor.mean(1)
            datos[f"{nombre}_max_{unidad}"] = valor.max(1)
            datos[f"{nombre}_de_{unidad}"] = valor.std(1)
        return pd.DataFrame(datos)

    def predicciones(self, descripcion):
        return self.intercepto + descripcion[self.variables].to_numpy() @ self.beta

    def controles_carga(self, compos, descripcion):
        limites = self.config["envolvente_desarrollo"]
        d5 = distancia_vecinos(descripcion, self.respaldo)
        fechas = self.fechas[compos]
        return pd.DataFrame({
            "masa": descripcion["masa_total_kg"].between(*limites["masa_total_kg"]),
            "altura": descripcion["altura_acero_mm"].between(*limites["altura_acero_mm"]),
            "geometria": (descripcion["diametro_max_m"].le(self.config["umbrales"]["diametro_exterior_ref_m"])
                          & descripcion["salto_diametro_max_m"].le(limites["salto_diametro_max_m"][1] + 1e-12)),
            "ventana_procedencia": (fechas.max(axis=1)-fechas.min(axis=1)) <= self.ventana,
            "respaldo": d5 <= self.respaldo["umbral"], "distancia_d5": d5,
            "base_maxima": descripcion["rango_base"].eq(1),
            "familia_practica": ((self.familia[compos] == self.config["familia"]).all(1)
                                  & (self.practica[compos] == self.config["practica"]).all(1)),
        })

    def evaluar(self, estado, pares=None, validacion_04=False):
        """Reconstruye 16 cruces por par y calcula restricciones y ahorros pareados."""
        pares = self.pares if pares is None else np.asarray(pares, dtype=int)
        fechas = self.fechas[estado[pares]].reshape(-1, 8)
        pares = pares[(fechas.max(1)-fechas.min(1)) <= self.ventana]
        cols = ["a", "b", "i", "j", "masa", "altura", "geometria", "respaldo_actual",
                "respaldo_propuesta", "factible", "base_maxima", "ahorro_h", "ahorro_pct", "p05_h", "estable", "promovible"]
        if not len(pares):
            return pd.DataFrame(columns=cols + self.variables)
        a, b = np.repeat(pares, 16, axis=0).T
        i, j = np.tile(self.pos_i, len(pares)), np.tile(self.pos_j, len(pares))
        ap, bp = estado[a].copy(), estado[b].copy()
        filas = np.arange(len(a))
        ap[filas, i], bp[filas, j] = bp[filas, j].copy(), ap[filas, i].copy()
        # Intercambiar dos posiciones de cargas válidas conserva las identidades y la población.
        variantes, inverso = np.unique(np.concatenate([ap, bp]), axis=0, return_inverse=True)
        actual = self.describir(estado)
        propuestas = self.describir(variantes)
        controles = self.controles_carga(variantes, propuestas)
        actuales_ctl = self.controles_carga(estado, actual)
        ia, ib = np.split(inverso, 2)
        evaluados = pd.DataFrame({"a": a, "b": b, "i": i, "j": j})
        for nombre in ("masa", "altura", "geometria", "base_maxima"):
            vals = controles[nombre].to_numpy()
            evaluados[nombre] = vals[ia] & vals[ib]
        soporte = controles["respaldo"].to_numpy()
        evaluados["respaldo_propuesta"] = soporte[ia] & soporte[ib]
        soporte_actual = actuales_ctl["respaldo"].to_numpy()
        evaluados["respaldo_actual"] = soporte_actual[a] & soporte_actual[b]
        adicional = controles["familia_practica"] & controles["ventana_procedencia"]
        evaluados["factible"] = evaluados[["masa","altura","geometria","respaldo_propuesta"]].all(1) & adicional.to_numpy()[ia] & adicional.to_numpy()[ib]
        xa, xp = actual[self.variables].to_numpy(), propuestas[self.variables].to_numpy()
        delta = xa[a]+xa[b]-xp[ia]-xp[ib]
        pred = self.predicciones(actual)
        evaluados["ahorro_h"] = delta @ self.beta
        evaluados["ahorro_pct"] = 100*evaluados["ahorro_h"]/(pred[a]+pred[b])
        elegibles = evaluados["factible"] if validacion_04 else (
            evaluados["factible"] & evaluados["respaldo_actual"] & evaluados["ahorro_h"].gt(self.resolucion))
        evaluados["p05_h"] = np.nan
        if elegibles.any():
            evaluados.loc[elegibles, "p05_h"] = np.quantile(delta[elegibles] @ self.bootstrap.T, .05, axis=1)
        evaluados["estable"] = evaluados["ahorro_h"].gt(self.tol) & evaluados["p05_h"].gt(self.tol)
        evaluados["promovible"] = (evaluados["factible"] & evaluados["respaldo_actual"] &
                                   evaluados["ahorro_h"].gt(self.resolucion) & evaluados["estable"])
        return pd.concat([evaluados, pd.DataFrame(delta, columns=self.variables)], axis=1)

    def aplicar(self, estado, mov, conservador, paso, objetivo):
        """Comprueba el estado real antes de aceptar y audita la transición completa."""
        a, b, i, j = (int(mov[k]) for k in ("a", "b", "i", "j"))
        actual = self.evaluar(estado, [[a, b]])
        fila = actual.loc[actual["i"].eq(i) & actual["j"].eq(j)]
        if len(fila) != 1 or not bool(fila.iloc[0]["promovible"]):
            raise AssertionError("El movimiento dejó de ser admisible en el estado vigente.")
        f = fila.iloc[0]
        if conservador and not bool(f["base_maxima"]):
            raise AssertionError("La base de una de las cargas no tiene masa máxima.")
        np.testing.assert_allclose([f["ahorro_h"], f["p05_h"]], [mov["ahorro_h"], mov["p05_h"]], atol=1e-9)
        actualizado = estado.copy()
        actualizado[a, i], actualizado[b, j] = estado[b, j], estado[a, i]
        assert actualizado.shape == estado.shape and actualizado.shape[1] == 4
        np.testing.assert_array_equal(np.sort(actualizado.ravel()), np.sort(estado.ravel()))
        assert np.unique(actualizado).size == actualizado.size
        np.testing.assert_equal(self.valores["masa_kg"][actualizado].sum(), self.valores["masa_kg"][estado].sum())
        assert ((self.familia[actualizado] == self.config["familia"]).all() and
                (self.practica[actualizado] == self.config["practica"]).all())
        nuevo = float(self.predicciones(self.describir(actualizado)).sum())
        assert nuevo < objetivo
        np.testing.assert_allclose(objetivo-nuevo, f["ahorro_h"], atol=1e-8, rtol=0)
        registro = {
            "paso": paso, "carga_a": self.ids[a], "carga_b": self.ids[b],
            "posicion_a": i+1, "posicion_b": j+1, "rollo_a": self.datos.iloc[estado[a,i]]["id_rollo"],
            "rollo_b": self.datos.iloc[estado[b,j]]["id_rollo"], "j_antes_h": objetivo, "j_despues_h": nuevo,
            "ahorro_h": float(f["ahorro_h"]), "p05_h": float(f["p05_h"]), "pasa_regla_base": bool(f["base_maxima"]),
            "identidades_masa_y_posiciones": True, "familia_practica": True, "ventana_procedencia": True,
            "masa_altura_y_geometria": True, "respaldo_actual_y_propuesto": True,
        }
        return actualizado, registro

    def estrategia(self, inicial, candidatos_iniciales, conservador=False, un_pase=False):
        estado = inicial.copy()
        objetivo = float(self.predicciones(self.describir(estado)).sum())
        cache, rechazados, pasos, usadas = {}, set(), [], set()

        def actualizar(tabla, pares):
            for a, b in pares:
                cache.pop((a, b), None)
            for fila in tabla.loc[tabla["promovible"].astype(bool)].to_dict("records"):
                a, b = fila["a"], fila["b"]
                if not fila["base_maxima"]:
                    rechazados.add((a, b, tuple(estado[a]), tuple(estado[b]), fila["i"], fila["j"]))
                    if conservador:
                        continue
                cache.setdefault((a, b), []).append(fila)

        actualizar(candidatos_iniciales, self.pares)
        while cache:
            opciones = (m for lista in cache.values() for m in lista)
            mejor = min(opciones, key=clave_movimiento)
            estado, paso = self.aplicar(estado, mejor, conservador, len(pasos)+1, objetivo)
            objetivo = paso["j_despues_h"]
            pasos.append(paso)
            a, b = mejor["a"], mejor["b"]
            usados = {a, b}
            if un_pase:
                usadas.update(usados)
                cache = {k: v for k, v in cache.items() if usadas.isdisjoint(k)}
            else:
                incidentes = self.pares[np.isin(self.pares, [a, b]).any(1)]
                actualizar(self.evaluar(estado, incidentes), incidentes)
        return estado, pd.DataFrame(pasos), len(rechazados)
