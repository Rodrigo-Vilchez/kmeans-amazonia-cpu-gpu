# Optimización del kernel GPU para K-means inter-imagen

Experimento de programación paralela sobre ocho imágenes Sentinel-2 (2019–2026)
de La Pampa, Madre de Dios. El aporte principal es evaluar optimizaciones del
kernel GPU para la asignación y reducción de K-means, y medir su efecto en el
ajuste completo. Como análisis complementario se estudia cuándo conviene repartir
el trabajo entre CPU y GPU mediante un modelo de costo.

Proyecto del curso de Programación Paralela, Universidad Nacional de Ingeniería.
Autor: Rodrigo Alonso Vilchez Tello. Profesor: Raul Huarote.

## Requisitos
- Linux con GPU NVIDIA y controlador 580.65 o superior (CUDA 13)
- Python 3.14

## Resultado principal: optimización del kernel GPU

`src/variantes_gpu.py` compara cuatro versiones del kernel en ocho imágenes
(42 536 592 píxeles), con `K = 5, 12`, tres tamaños de lanzamiento y 15
repeticiones por medición. La comparación controlada usa el mismo lanzamiento
de 16 384 hilos para cada variante:

| Variante | K = 5 (ms) | K = 12 (ms) |
|---|---:|---:|
| V1: referencia, acumuladores de 64 bits | 25,53 | 65,80 |
| V2: acumuladores de 32 bits | 7,23 | 24,60 |
| V3: píxel RGB empaquetado | 7,09 | 24,37 |
| V4: reducción atómica en GPU | 6,57 | 23,27 |

Para `K = 5`, V4 redujo el tiempo por pasada de 25,53 a 6,57 ms (74,3 %; factor
de aceleración 3,9×). La Tabla anterior mantiene constante el número de hilos;
no se deben comparar variantes con distintos tamaños de lanzamiento como si
el cambio proviniera únicamente del kernel.

En el ajuste completo de `K = 5` sobre las ocho imágenes, la GPU tardó 0,558 s
frente a 8,511 s en la versión secuencial (15,3×); CPU tardó 2,246 s. Las
implementaciones completaron 69 iteraciones y obtuvieron centroides coincidentes
dentro de una tolerancia absoluta de `10⁻³`.

Para repetir el perfilado de kernels (requiere imágenes descargadas y GPU NVIDIA):

```bash
python src/variantes_gpu.py
```

El script escribe sus nuevas mediciones en `salida/variantes_gpu.csv`. Los
resultados tabulados arriba corresponden a `resultados/variantes_gpu.csv`;
los tiempos dependen del equipo, el estado térmico y la configuración de energía.

## Análisis complementario: selector CPU-GPU

El planificador se conserva como experimento secundario, no como la mejora
principal del trabajo. Usa 2019–2024 para calibración y reserva 2025–2026 para
prueba temporal. Los tamaños de prueba se muestrean proporcionalmente por fecha;
la búsqueda de reparto cubre `alfa = 0..1` en pasos de 0,025. El modelo de
dispositivo se ajusta como `T_d(N,K) = h_d + N(a_d + b_d K)` y el sobrecosto de
concurrencia como `I = alfa(1-alfa)(c0 + cN*N/Nmax + cK*K)`.

En la corrida guardada en `salida_planificador_piloto/`, el arrepentimiento
medio frente al mejor reparto medido fue 9,9 % para el selector del modelo y
3,8 % para un piloto de cinco opciones simulado retrospectivamente. El piloto
no fue una ejecución independiente en línea. El trabajo completo excede el
rango de calibración: el selector se abstiene del modo híbrido y elige GPU.
La fila del selector y la de GPU usan el mismo modo; su diferencia de 1,5 %
en tres repeticiones no demuestra una mejora significativa.

Para reproducir ese análisis (requiere las imágenes y GPU NVIDIA):

```bash
python src/planificador.py --reps 11 --output salida_planificador_piloto
```

`--reps` controla las repeticiones por medición (mínimo 3). `--seed` controla
el muestreo; la inicialización k-means++ conserva la semilla 42.
`aplicacion_completa.csv` incluye inicialización y empaquetado/carga inicial
a GPU, pero excluye lectura desde disco, compilación JIT y generación final
del mapa de etiquetas.

El planificador genera los siguientes archivos:

| Archivo | Contenido |
|---|---|
| `modelo.csv`, `modelo.txt`, `interferencia.csv` | Coeficientes, fechas de calibración y ruido |
| `calibracion.csv`, `hibridos_calibracion.csv` | Mediciones CPU/GPU e híbridas usadas en el ajuste |
| `curvas.csv` | Medianas e intervalos para los repartos probados |
| `validacion.csv` | Selector y piloto frente al barrido completo |
| `aplicacion_completa.csv` | Tiempos totales y verificación de centroides |

## Reproducción de figuras anteriores

`src/experimentos.py` y `src/figuras.py` regeneran los resultados y figuras del
borrador anterior del artículo en `salida/`. La validación de reparto de ese
script usa prefijos cronológicos y no es la validación independiente del nuevo
experimento; no mezclar sus CSV con `salida_planificador_piloto/` ni usarlos para
sostener la nueva conclusión. `src/variantes_gpu.py` reproduce la comparación
de kernels de GPU previamente registrada.

## Estructura
| Ruta | Contenido |
|---|---|
| `src/kmeans.py` | Implementaciones del algoritmo |
| `src/modelo_reparto.py` | Ajuste del modelo de costo y regla conservadora de selección |
| `src/muestreo.py` | Muestreo reproducible por fecha |
| `src/planificador.py` | Experimento complementario: selector, calibración y validación temporal |
| `src/experimentos.py` | Experimentos y figuras del borrador anterior |
| `src/variantes_gpu.py` | Variantes del kernel de GPU |
| `resultados/` | Mediciones usadas en el artículo |
| `docs/` | Artículo en formato PLOS ONE |

## Pruebas del modelo

```bash
python -m unittest discover -s tests -v
```

La clasificación de cobertura es exploratoria: K-means usa RGB y las clases no
están validadas como categorías de bosque/minería. No interpretar la serie como
una medición validada de deforestación.

## Perfilado y clasificación exploratoria

`resultados/resumen.txt` conserva un perfilado anterior de escalabilidad. Las
figuras de clasificación RGB son exploratorias y no tienen validación de campo;
las clases no están validadas como categorías de bosque/minería, por lo que sus
superficies no deben interpretarse como mediciones de deforestación. Los mapas
incluyen datos modificados de Copernicus Sentinel.
