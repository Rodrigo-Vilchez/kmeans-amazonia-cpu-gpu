"""Calibra y valida un planificador CPU-GPU con fechas separadas."""
import argparse
import csv
import os
import time
import warnings

import numba
import numpy as np
from PIL import Image

from kmeans import GPU, ajustar, iniciales, paso_cpu, paso_hibrido, paso_sec
from muestreo import muestra_estratificada
from modelo_reparto import (
    ajustar_interferencia,
    ajustar_modelo,
    grilla_alfa,
    planificar,
    planificar_piloto,
    predecir_hibrido,
    ruido_relativo,
)

warnings.filterwarnings("ignore", message="Grid size")

ANIOS = tuple(range(2019, 2027))
ANIOS_CAL = tuple(range(2019, 2025))
ANIOS_PRUEBA = (2025, 2026)
K_CAL = (3, 5, 8, 12, 16)
K_PRUEBA = (5, 12)
ALFAS_CAL = (0.1, 0.25, 0.5, 0.7, 0.75, 0.85, 0.9)
ALFAS_PILOTO = (0.0, 0.5, 0.75, 0.9, 1.0)
SEMILLA_KMEANS = 42
SALIDA = "salida_planificador"


def guardar(nombre, cabecera, filas, salida=SALIDA):
    with open(os.path.join(salida, nombre), "w", newline="") as archivo:
        escritor = csv.writer(archivo)
        escritor.writerow(cabecera)
        escritor.writerows(filas)


def cargar_imagenes():
    imagenes = {}
    forma = None
    for anio in ANIOS:
        imagen = np.asarray(Image.open(f"imagenes/{anio}.png").convert("RGB"))
        if forma is None:
            forma = imagen.shape
        elif imagen.shape != forma:
            raise ValueError(f"La imagen de {anio} tiene forma {imagen.shape}; se esperaba {forma}.")
        imagenes[anio] = np.ascontiguousarray(imagen.reshape(-1, 3))
    return imagenes, forma


def medir(funcion, repeticiones):
    funcion()
    tiempos = []
    for _ in range(repeticiones):
        inicio = time.perf_counter()
        funcion()
        tiempos.append(time.perf_counter() - inicio)
    return tiempos


def workload_gpu(datos, hilos):
    dispositivo = GPU(datos)
    dispositivo.hilos.update(hilos)
    return dispositivo


def error_relativo_medio(predichos, medidos):
    return float(np.mean(np.abs(np.asarray(predichos) - medidos) / medidos) * 100)


def medir_aplicacion_completa(
    imagenes, modelos, interferencia, ruido, rango_n, hilos_gpu, repeticiones, salida
):
    """Compara el costo completo de ajuste, incluido empaquetado y carga inicial a GPU."""
    datos = np.ascontiguousarray(np.concatenate([imagenes[a] for a in ANIOS]))
    n = len(datos)
    k = 5
    plan = planificar(
        modelos["cpu"], modelos["gpu"], n, k, 0.0, ruido,
        rango_n_calibrado=rango_n,
        interferencia=interferencia,
    )
    repeticiones_completas = min(3, repeticiones)
    modos = ("secuencial", "cpu", "gpu", "selector")
    resultados = {}
    filas = []

    def ejecutar_modo(modo):
        inicio = time.perf_counter()
        centros = iniciales(datos, k, semilla=SEMILLA_KMEANS)
        elegido = plan.modo if modo == "selector" else modo
        if elegido == "secuencial":
            paso = lambda c: paso_sec(datos, c)
        elif elegido == "cpu":
            numba.set_num_threads(numba.config.NUMBA_NUM_THREADS)
            paso = lambda c: paso_cpu(datos, c)
        else:
            dispositivo = GPU(datos)
            dispositivo.hilos.update(hilos_gpu)
            if elegido == "gpu":
                paso = lambda c: dispositivo.paso(c)
            else:
                paso = lambda c: paso_hibrido(dispositivo, datos, c, plan.alfa)
        centros_finales, iteraciones = ajustar(paso, centros)
        return time.perf_counter() - inicio, centros_finales, iteraciones

    print(
        f"Aplicación completa: selector={plan.modo}, alfa={plan.alfa:.3f}; "
        f"prueba integral de {n:,} píxeles. {plan.motivo}"
    )
    referencia = None
    for modo in modos:
        tiempos = []
        for _ in range(repeticiones_completas):
            tiempo, centros, iteraciones = ejecutar_modo(modo)
            tiempos.append(tiempo)
            resultados[modo] = centros
        if referencia is None:
            referencia = resultados[modo]
        iguales = bool(np.allclose(referencia, resultados[modo], atol=1e-3))
        if not iguales:
            raise AssertionError(f"El modo {modo} no conserva los centroides de referencia.")
        mediana = float(np.median(tiempos))
        filas.append([
            modo, plan.modo, plan.alfa, plan.motivo, mediana, iteraciones, iguales
        ])
        print(f"  {modo:12s} {mediana:.3f} s, {iteraciones} iteraciones, centroides iguales")

    tiempo_gpu = next(fila[4] for fila in filas if fila[0] == "gpu")
    filas = [
        fila + [tiempo_gpu / fila[4], (tiempo_gpu - fila[4]) / tiempo_gpu * 100]
        for fila in filas
    ]
    guardar(
        "aplicacion_completa.csv",
        [
            "version", "modo_selector", "alfa_selector", "motivo_selector",
            "tiempo_total_s", "iteraciones", "centroides_iguales", "aceleracion_vs_gpu",
            "ganancia_vs_gpu_pct",
        ],
        filas,
        salida,
    )


def ejecutar(repeticiones=11, semilla=20261214, salida=SALIDA):
    if repeticiones < 3:
        raise ValueError("Use al menos 3 repeticiones para estimar la variabilidad.")
    os.makedirs(salida, exist_ok=True)
    numba.set_num_threads(numba.config.NUMBA_NUM_THREADS)
    hilos_cpu = numba.get_num_threads()

    imagenes, forma = cargar_imagenes()
    n_cal = sum(len(imagenes[a]) for a in ANIOS_CAL)
    n_prueba = sum(len(imagenes[a]) for a in ANIOS_PRUEBA)
    print(
        f"Calibración: {ANIOS_CAL[0]}-{ANIOS_CAL[-1]} ({n_cal:,} píxeles); "
        f"prueba reservada: {ANIOS_PRUEBA[0]}-{ANIOS_PRUEBA[-1]} ({n_prueba:,}); "
        f"CPU: {hilos_cpu} hilos."
    )

    tamanos_cal = sorted(set(max(1, n_cal // divisor) for divisor in (16, 8, 2)) | {n_cal})
    tamanos_prueba = sorted(set(max(1, n_prueba * parte // 4) for parte in (1, 2, 3, 4)))
    datos_cal = {
        n: muestra_estratificada(imagenes, ANIOS_CAL, n, semilla + i)
        for i, n in enumerate(tamanos_cal)
    }
    datos_prueba = {
        n: muestra_estratificada(imagenes, ANIOS_PRUEBA, n, semilla + 100 + i)
        for i, n in enumerate(tamanos_prueba)
    }
    x_cal_completo = datos_cal[n_cal]
    centroides = {
        k: iniciales(x_cal_completo, k, semilla=SEMILLA_KMEANS)
        for k in set(K_CAL + K_PRUEBA)
    }

    print("Ajustando configuración de GPU sobre el conjunto de calibración...")
    gpu_cal_completo = GPU(x_cal_completo)
    hilos_gpu = {
        k: gpu_cal_completo.ajustar_hilos(centroides[k])
        for k in sorted(centroides)
    }
    configuracion_gpu = {k: h for k, h in hilos_gpu.items()}

    dispositivos_cal = {
        n: workload_gpu(datos, configuracion_gpu)
        for n, datos in datos_cal.items()
    }
    dispositivos_prueba = {
        n: workload_gpu(datos, configuracion_gpu)
        for n, datos in datos_prueba.items()
    }

    modelo_puntos = {"cpu": [], "gpu": []}
    ruido_muestras = []
    calibraciones = {}
    hibridos_cal = []
    print("Midiendo calibración CPU/GPU e interacción...")
    for n, datos in datos_cal.items():
        dispositivo = dispositivos_cal[n]
        for k in K_CAL:
            if n == n_cal and k == K_CAL[0]:
                referencia = paso_sec(datos[:100000], centroides[k])
                if not np.array_equal(referencia, paso_cpu(datos[:100000], centroides[k])):
                    raise AssertionError("La implementación CPU no coincide con la referencia.")
                if not np.array_equal(referencia, dispositivo.paso(centroides[k], 100000)):
                    raise AssertionError("La implementación GPU no coincide con la referencia.")

            cpu_tiempos = medir(
                lambda d=datos, c=centroides[k]: paso_cpu(d, c), repeticiones
            )
            gpu_tiempos = medir(
                lambda g=dispositivo, c=centroides[k]: g.paso(c), repeticiones
            )
            cpu_mediana = float(np.median(cpu_tiempos))
            gpu_mediana = float(np.median(gpu_tiempos))
            modelo_puntos["cpu"].append((n, k, cpu_mediana))
            modelo_puntos["gpu"].append((n, k, gpu_mediana))
            ruido_muestras.extend((cpu_tiempos, gpu_tiempos))
            calibraciones[(n, k)] = (cpu_mediana, gpu_mediana)
            print(
                f"  N={n:,} K={k}: CPU {cpu_mediana*1000:.2f} ms, "
                f"GPU {gpu_mediana*1000:.2f} ms"
            )
            for alfa in ALFAS_CAL:
                tiempos = medir(
                    lambda g=dispositivo, d=datos, c=centroides[k], a=alfa:
                        paso_hibrido(g, d, c, a),
                    repeticiones,
                )
                hibridos_cal.append((n, k, alfa, tiempos))
                ruido_muestras.append(tiempos)
                print(
                    f"    híbrido alfa={alfa:.2f}: "
                    f"{np.median(tiempos)*1000:.2f} ms"
                )

    modelos = {
        modo: ajustar_modelo(puntos)
        for modo, puntos in modelo_puntos.items()
    }
    ruido = ruido_relativo(ruido_muestras)
    rango_n = (min(tamanos_cal), max(tamanos_cal))
    puntos_interferencia = []
    filas_hibridos_cal = []
    medianas_hibridos = {}
    for n, k, alfa, tiempos in hibridos_cal:
        mediana = float(np.median(tiempos))
        base = predecir_hibrido(modelos["cpu"], modelos["gpu"], n, k, alfa)
        sobrecosto = max(0.0, mediana - base)
        puntos_interferencia.append((n, k, alfa, sobrecosto))
        medianas_hibridos[(n, k, alfa)] = mediana
        filas_hibridos_cal.append([
            n, k, alfa, mediana, base, sobrecosto,
            float(np.percentile(tiempos, 25)),
            float(np.percentile(tiempos, 75)),
        ])
    interferencia = ajustar_interferencia(puntos_interferencia, rango_n[1])
    with open(os.path.join(salida, "modelo.txt"), "w") as archivo:
        archivo.write(f"Fechas de calibración: {ANIOS_CAL}\n")
        archivo.write(f"Fechas reservadas para prueba: {ANIOS_PRUEBA}\n")
        archivo.write(f"Rango N calibrado: {rango_n[0]}-{rango_n[1]} píxeles\n")
        archivo.write(f"Ruido relativo robusto (MAD): {ruido:.6f}\n")
        archivo.write(f"Factor de seguridad: 2.0 x ruido relativo\n")
        archivo.write(f"Alfas del piloto en carga objetivo: {ALFAS_PILOTO}\n")
        archivo.write(
            "Interferencia concurrente: "
            f"c0={interferencia.c0:.9g}, cN={interferencia.c_n:.9g}, "
            f"cK={interferencia.c_k:.9g}, escalaN={interferencia.escala_n:.9g}\n"
        )
        for modo, modelo in modelos.items():
            archivo.write(
                f"{modo}: h={modelo.h:.9g}, a={modelo.a:.9g}, b={modelo.b:.9g}\n"
            )

    hibridos_alpha05 = {
        (n, k): medianas_hibridos[(n, k, 0.5)]
        for n, k in calibraciones
    }
    guardar(
        "modelo.csv",
        ["modo", "h_s", "a_s_por_pixel", "b_s_por_pixel_clase"],
        [[modo, modelo.h, modelo.a, modelo.b] for modo, modelo in modelos.items()],
        salida,
    )
    guardar(
        "interferencia.csv",
        ["c0_s", "cN_s", "cK_s", "escala_N"],
        [[interferencia.c0, interferencia.c_n, interferencia.c_k, interferencia.escala_n]],
        salida,
    )
    guardar(
        "calibracion.csv",
        ["N", "K", "t_cpu_s", "t_gpu_s", "t_hibrido_alfa_05_s"],
        [
            [
                n,
                k,
                calibraciones[(n, k)][0],
                calibraciones[(n, k)][1],
                hibridos_alpha05[(n, k)],
            ]
            for n, k in sorted(calibraciones)
        ],
        salida,
    )
    guardar(
        "hibridos_calibracion.csv",
        ["N", "K", "alfa", "t_medido_s", "t_base_s", "sobrecosto_s", "q25_s", "q75_s"],
        filas_hibridos_cal,
        salida,
    )

    print(
        f"Modelo ajustado: ruido MAD={ruido*100:.2f}%, "
        f"interferencia alfa-dependiente calibrada en {len(filas_hibridos_cal)} puntos. "
        "Validando en fechas reservadas..."
    )
    alfas = grilla_alfa()
    filas_curvas = []
    filas_validacion = []
    errores_modelo = []
    for n, datos in datos_prueba.items():
        dispositivo = dispositivos_prueba[n]
        for k in K_PRUEBA:
            referencia = paso_sec(datos[:100000], centroides[k])
            if not np.array_equal(referencia, paso_cpu(datos[:100000], centroides[k])):
                raise AssertionError(f"CPU no coincide en la carga reservada N={n}, K={k}.")
            if not np.array_equal(referencia, dispositivo.paso(centroides[k], 100000)):
                raise AssertionError(f"GPU no coincide en la carga reservada N={n}, K={k}.")
            if not np.array_equal(
                referencia,
                paso_hibrido(dispositivo, datos[:100000], centroides[k], 0.37),
            ):
                raise AssertionError(f"Híbrido no coincide en la carga reservada N={n}, K={k}.")
            plan = planificar(
                modelos["cpu"],
                modelos["gpu"],
                n,
                k,
                0.0,
                ruido,
                rango_n_calibrado=rango_n,
                interferencia=interferencia,
            )
            alfas_evaluados = sorted(set(map(float, alfas)) | {plan.alfa})
            mediciones = {}
            predicciones = {}
            orden_alfas = np.random.default_rng(semilla + n + k).permutation(
                alfas_evaluados
            )
            for alfa in orden_alfas:
                predicciones[alfa] = predecir_hibrido(
                    modelos["cpu"],
                    modelos["gpu"],
                    n,
                    k,
                    alfa,
                    interferencia=interferencia,
                )
                if alfa == 0:
                    funcion = lambda d=datos, c=centroides[k]: paso_cpu(d, c)
                elif alfa == 1:
                    funcion = lambda g=dispositivo, c=centroides[k]: g.paso(c)
                else:
                    funcion = lambda a=alfa, g=dispositivo, d=datos, c=centroides[k]: (
                        paso_hibrido(g, d, c, a)
                    )
                mediciones[alfa] = medir(funcion, repeticiones)

            medianas = {alfa: float(np.median(ts)) for alfa, ts in mediciones.items()}
            tiempos_grilla = {alfa: medianas[alfa] for alfa in map(float, alfas)}
            alfa_mejor = min(tiempos_grilla, key=tiempos_grilla.get)
            alfa_plan = plan.alfa
            t_cpu = medianas[0.0]
            t_gpu = medianas[1.0]
            t_plan = medianas[alfa_plan]
            t_mejor = tiempos_grilla[alfa_mejor]
            t_mejor_puro = min(t_cpu, t_gpu)
            predicciones_grid = [predicciones[alfa] for alfa in map(float, alfas)]
            mediciones_grid = [tiempos_grilla[alfa] for alfa in map(float, alfas)]
            error = error_relativo_medio(predicciones_grid, mediciones_grid)
            errores_modelo.append(error)
            mediciones_piloto = {
                alfa: mediciones[alfa][:1]
                for alfa in ALFAS_PILOTO
            }
            plan_piloto = planificar_piloto(mediciones_piloto, ruido_previo=ruido)
            t_piloto = medianas[plan_piloto.alfa]
            t_piloto_puro = min(t_cpu, t_gpu)
            arrepentimiento_piloto = (t_piloto / t_mejor - 1) * 100
            costo_piloto = 2 * sum(
                float(mediciones_piloto[alfa][0])
                for alfa in ALFAS_PILOTO
            )

            for alfa in alfas_evaluados:
                filas_curvas.append([
                    n, k, alfa, medianas[alfa], predicciones[alfa],
                    float(np.percentile(mediciones[alfa], 25)),
                    float(np.percentile(mediciones[alfa], 75)),
                    alfa in ALFAS_PILOTO,
                ])
            filas_validacion.append([
                n, k, plan.modo, plan.alfa, t_plan, t_cpu, t_gpu, alfa_mejor,
                t_mejor, (t_plan / t_mejor - 1) * 100,
                (t_mejor_puro - t_plan) / t_mejor_puro * 100,
                error, plan.margen_ruido, plan.motivo,
                plan_piloto.modo, plan_piloto.alfa, t_piloto,
                arrepentimiento_piloto,
                (t_piloto_puro - t_piloto) / t_piloto_puro * 100,
                costo_piloto,
            ])
            print(
                f"  PRUEBA N={n:,} K={k}: selector={plan.modo} alfa={plan.alfa:.3f}, "
                f"{t_plan*1000:.2f} ms; mejor barrido alfa={alfa_mejor:.3f}, "
                f"{t_mejor*1000:.2f} ms; piloto={plan_piloto.modo} "
                f"alfa={plan_piloto.alfa:.2f}, arrepentimiento="
                f"{arrepentimiento_piloto:.1f}%; error modelo={error:.1f}%"
            )

    guardar(
        "validacion.csv",
        [
            "N", "K", "modo_selector", "alfa_selector", "t_selector_s",
            "t_cpu_s", "t_gpu_s", "alfa_mejor_barrido", "t_mejor_barrido_s",
            "arrepentimiento_pct", "ganancia_vs_mejor_puro_pct",
            "error_modelo_pct", "margen_ruido_s", "motivo_selector",
            "modo_piloto", "alfa_piloto", "t_piloto_s",
            "arrepentimiento_piloto_pct", "ganancia_piloto_vs_puro_pct",
            "costo_piloto_s",
        ],
        filas_validacion,
        salida,
    )
    guardar(
        "curvas.csv",
        [
            "N", "K", "alfa", "t_medido_s", "t_modelo_s", "q25_s",
            "q75_s", "candidato_piloto",
        ],
        filas_curvas,
        salida,
    )
    medir_aplicacion_completa(
        imagenes,
        modelos,
        interferencia,
        ruido,
        rango_n,
        configuracion_gpu,
        repeticiones,
        salida,
    )
    arrepentimientos = [fila[9] for fila in filas_validacion]
    arrepentimientos_piloto = [fila[17] for fila in filas_validacion]
    print(
        f"Validación terminada. Error relativo medio: {np.mean(errores_modelo):.1f}%; "
        f"arrepentimiento del modelo: {np.mean(arrepentimientos):.1f}%; "
        f"del piloto: {np.mean(arrepentimientos_piloto):.1f}%. "
        f"Resultados: {salida}/"
    )
    return {
        "forma": forma,
        "interferencia": interferencia,
        "ruido": ruido,
        "modelos": modelos,
        "validacion": filas_validacion,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reps", type=int, default=11, help="Repeticiones por medición (mínimo 3).")
    parser.add_argument("--seed", type=int, default=20261214, help="Semilla de muestreo.")
    parser.add_argument("--output", default=SALIDA, help="Directorio para los CSV y el resumen.")
    args = parser.parse_args()
    ejecutar(repeticiones=args.reps, semilla=args.seed, salida=args.output)


if __name__ == "__main__":
    main()
