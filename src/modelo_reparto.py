"""Modelos de costo y politica conservadora para el reparto CPU-GPU."""
from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class ModeloTiempo:
    h: float
    a: float
    b: float

    def predecir(self, n, k):
        return self.h + n * (self.a + self.b * k)

    def costo_por_pixel(self, k):
        return self.a + self.b * k


@dataclass(frozen=True)
class Plan:
    modo: str
    alfa: float
    tiempo_estimado: float
    tiempo_mejor_puro: float
    margen_ruido: float
    motivo: str


@dataclass(frozen=True)
class ModeloInterferencia:
    c0: float
    c_n: float
    c_k: float
    escala_n: float

    def predecir(self, n, k, alfa):
        fraccion_concurrente = alfa * (1.0 - alfa)
        if fraccion_concurrente <= 0:
            return 0.0
        costo = self.c0 + self.c_n * (n / self.escala_n) + self.c_k * k
        return fraccion_concurrente * max(0.0, costo)


def ajustar_modelo(puntos):
    """Ajusta t=h+N(a+bK) minimizando el error cuadratico relativo."""
    datos = np.asarray(puntos, dtype=np.float64)
    if datos.ndim != 2 or datos.shape[1] != 3 or len(datos) < 3:
        raise ValueError("Se requieren al menos tres filas [N, K, tiempo].")
    n, k, t = datos.T
    if np.any(n <= 0) or np.any(k <= 0) or np.any(t <= 0):
        raise ValueError("N, K y los tiempos deben ser positivos.")

    escala_n = float(np.max(n))
    diseno = np.column_stack((np.ones_like(n), n / escala_n, n / escala_n * k))
    diseno_relativo = diseno / t[:, None]
    respuesta = np.ones_like(t)

    mejor = None
    for mascara in range(1, 1 << diseno.shape[1]):
        libres = [i for i in range(diseno.shape[1]) if mascara & (1 << i)]
        ajuste, *_ = np.linalg.lstsq(diseno_relativo[:, libres], respuesta, rcond=None)
        if np.any(ajuste < -1e-12):
            continue
        parametros = np.zeros(diseno.shape[1], dtype=np.float64)
        parametros[libres] = np.maximum(ajuste, 0.0)
        error = float(np.sum((diseno_relativo @ parametros - respuesta) ** 2))
        if mejor is None or error < mejor[0]:
            mejor = (error, parametros)
    if mejor is None:
        raise ValueError("No fue posible ajustar coeficientes no negativos.")

    h, a_escalado, b_escalado = mejor[1]
    return ModeloTiempo(float(h), float(a_escalado / escala_n), float(b_escalado / escala_n))


def ajustar_interferencia(puntos, escala_n):
    """Ajusta el sobrecosto concurrente según N, K y el reparto alfa."""
    datos = np.asarray(puntos, dtype=np.float64)
    if datos.ndim != 2 or datos.shape[1] != 4 or len(datos) < 3:
        raise ValueError("Se requieren filas [N, K, alfa, sobrecosto].")
    n, k, alfa, sobrecosto = datos.T
    if escala_n <= 0 or np.any(n <= 0) or np.any(k <= 0):
        raise ValueError("N, K y la escala de N deben ser positivos.")
    if np.any((alfa < 0) | (alfa > 1)) or np.any(sobrecosto < 0):
        raise ValueError("alfa debe estar en [0, 1] y el sobrecosto no puede ser negativo.")

    q = alfa * (1.0 - alfa)
    diseno = np.column_stack((q, q * n / escala_n, q * k))
    mejor = None
    for mascara in range(1, 1 << diseno.shape[1]):
        libres = [i for i in range(diseno.shape[1]) if mascara & (1 << i)]
        ajuste, *_ = np.linalg.lstsq(diseno[:, libres], sobrecosto, rcond=None)
        if np.any(ajuste < -1e-12):
            continue
        parametros = np.zeros(diseno.shape[1], dtype=np.float64)
        parametros[libres] = np.maximum(ajuste, 0.0)
        error = float(np.sum((diseno @ parametros - sobrecosto) ** 2))
        if mejor is None or error < mejor[0]:
            mejor = (error, parametros)
    if mejor is None:
        raise ValueError("No fue posible ajustar el sobrecosto de concurrencia.")
    parametros = mejor[1]
    return ModeloInterferencia(
        float(parametros[0]),
        float(parametros[1]),
        float(parametros[2]),
        float(escala_n),
    )


def predecir_hibrido(modelo_cpu, modelo_gpu, n, k, alfa, delta=0.0, interferencia=None):
    if not 0 <= alfa <= 1:
        raise ValueError("alfa debe estar entre 0 y 1.")
    if alfa == 0:
        return modelo_cpu.predecir(n, k)
    if alfa == 1:
        return modelo_gpu.predecir(n, k)
    tc = modelo_cpu.costo_por_pixel(k)
    tg = modelo_gpu.costo_por_pixel(k)
    return max(
        modelo_gpu.h + alfa * n * tg + (
            interferencia.predecir(n, k, alfa) if interferencia else delta
        ),
        modelo_cpu.h + (1 - alfa) * n * tc + (
            interferencia.predecir(n, k, alfa) if interferencia else delta
        ),
    )


def alfa_optimo(modelo_cpu, modelo_gpu, n, k, delta):
    tc = modelo_cpu.costo_por_pixel(k)
    tg = modelo_gpu.costo_por_pixel(k)
    if tc + tg <= 0:
        return 0.5
    numerador = n * tc + modelo_cpu.h + delta - modelo_gpu.h
    return float(np.clip(numerador / (n * (tc + tg)), 0.0, 1.0))


def ruido_relativo(mediciones):
    """Estimador robusto del ruido relativo: MAD escalada respecto a la mediana."""
    tasas = []
    for valores in mediciones:
        x = np.asarray(valores, dtype=np.float64)
        mediana = float(np.median(x))
        if mediana > 0 and len(x) > 1:
            mad = float(np.median(np.abs(x - mediana)))
            tasas.append(1.4826 * mad / mediana)
    return float(np.median(tasas)) if tasas else 0.0


def planificar(
    modelo_cpu,
    modelo_gpu,
    n,
    k,
    delta,
    ruido,
    rango_n_calibrado=None,
    factor_seguridad=2.0,
    interferencia=None,
):
    """Usa híbrido solo si su ganancia predicha supera el ruido de medicion."""
    t_cpu = modelo_cpu.predecir(n, k)
    t_gpu = modelo_gpu.predecir(n, k)
    modo_puro = "cpu" if t_cpu <= t_gpu else "gpu"
    t_puro = min(t_cpu, t_gpu)

    if rango_n_calibrado is not None:
        minimo, maximo = rango_n_calibrado
        if not minimo <= n <= maximo:
            return Plan(
                modo_puro,
                0.0 if modo_puro == "cpu" else 1.0,
                t_puro,
                t_puro,
                max(0.0, float(ruido)) * factor_seguridad * t_puro,
                "N fuera del rango calibrado; se abstiene del modo híbrido.",
            )

    if interferencia is None:
        alfa = alfa_optimo(modelo_cpu, modelo_gpu, n, k, delta)
        t_hibrido = predecir_hibrido(modelo_cpu, modelo_gpu, n, k, alfa, delta)
    else:
        alfas = grilla_alfa()
        alfa = float(min(
            alfas,
            key=lambda a: predecir_hibrido(
                modelo_cpu, modelo_gpu, n, k, float(a), interferencia=interferencia
            ),
        ))
        t_hibrido = predecir_hibrido(
            modelo_cpu, modelo_gpu, n, k, alfa, interferencia=interferencia
        )
    margen = max(0.0, float(ruido)) * factor_seguridad * t_puro
    if 0 < alfa < 1 and t_puro - t_hibrido > margen:
        return Plan(
            "hibrido",
            alfa,
            t_hibrido,
            t_puro,
            margen,
            "Ganancia predicha supera el margen de ruido.",
        )
    return Plan(
        modo_puro,
        0.0 if modo_puro == "cpu" else 1.0,
        t_puro,
        t_puro,
        margen,
        "La ganancia híbrida no supera el margen de ruido.",
    )


def planificar_piloto(mediciones, factor_seguridad=2.0, ruido_previo=0.0):
    """Escoge entre una grilla corta de repartos medidos en la carga objetivo."""
    if 0.0 not in mediciones or 1.0 not in mediciones:
        raise ValueError("El piloto debe medir CPU sola (alfa=0) y GPU sola (alfa=1).")
    if factor_seguridad < 0 or ruido_previo < 0 or any(
        not len(tiempos) for tiempos in mediciones.values()
    ):
        raise ValueError("Las mediciones deben tener valores y los márgenes no pueden ser negativos.")
    medianas = {
        float(alfa): float(np.median(tiempos))
        for alfa, tiempos in mediciones.items()
    }
    if 0.0 not in medianas or 1.0 not in medianas:
        raise ValueError("Cada candidato del piloto debe tener al menos una medición.")
    puro_alfa = min((0.0, 1.0), key=medianas.get)
    puro = medianas[puro_alfa]
    hibridos = [alfa for alfa in medianas if 0 < alfa < 1]
    ruido = max(float(ruido_previo), ruido_relativo(mediciones.values()))
    margen = max(0.0, ruido) * factor_seguridad * puro
    if not hibridos:
        return Plan(
            "cpu" if puro_alfa == 0 else "gpu",
            puro_alfa,
            puro,
            puro,
            margen,
            "El piloto solo midió modos puros.",
        )

    alfa = min(hibridos, key=medianas.get)
    hibrido = medianas[alfa]
    if puro - hibrido > margen:
        return Plan(
            "hibrido",
            alfa,
            hibrido,
            puro,
            margen,
            "El piloto confirma una mejora superior al margen de ruido.",
        )
    return Plan(
        "cpu" if puro_alfa == 0 else "gpu",
        puro_alfa,
        puro,
        puro,
        margen,
        "El piloto no confirma una mejora híbrida robusta.",
    )


def grilla_alfa(pasos=40):
    if pasos < 1:
        raise ValueError("pasos debe ser positivo.")
    return np.linspace(0.0, 1.0, pasos + 1)
