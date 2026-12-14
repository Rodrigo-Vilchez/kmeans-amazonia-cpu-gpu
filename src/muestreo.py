"""Muestreo estratificado y reproducible de píxeles por fecha."""
import numpy as np


def muestra_estratificada(imagenes, anios, n, semilla):
    """Muestrea proporcionalmente y mezcla años para evitar cortes cronológicos."""
    longitudes = np.array([len(imagenes[anio]) for anio in anios], dtype=np.int64)
    total = int(longitudes.sum())
    if not 0 < n <= total:
        raise ValueError(f"N={n} debe estar entre 1 y {total}.")
    rng = np.random.default_rng(semilla)
    if n == total:
        muestra = np.ascontiguousarray(np.concatenate([imagenes[a] for a in anios]))
        rng.shuffle(muestra, axis=0)
        return muestra

    cuotas_exactas = n * longitudes / total
    cuotas = np.floor(cuotas_exactas).astype(np.int64)
    faltantes = n - int(cuotas.sum())
    orden = np.argsort(-(cuotas_exactas - cuotas))
    cuotas[orden[:faltantes]] += 1

    muestras = []
    for anio, cantidad in zip(anios, cuotas):
        fuente = imagenes[anio]
        indices = rng.choice(len(fuente), size=int(cantidad), replace=False)
        muestras.append(fuente[indices])
    muestra = np.ascontiguousarray(np.concatenate(muestras))
    rng.shuffle(muestra, axis=0)
    return muestra
