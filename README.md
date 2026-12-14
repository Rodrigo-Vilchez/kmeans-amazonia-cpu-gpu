# Planificación adaptativa CPU-GPU para K-means inter-imagen

Experimento de programación paralela sobre ocho imágenes Sentinel-2 (2019–2026)
de La Pampa, Madre de Dios. La pregunta principal es cuándo conviene ejecutar
K-means inter-imagen en CPU, GPU o de forma híbrida, y si un modelo de costo
puede elegirlo de manera fiable en fechas que no participaron en la calibración.

Proyecto del curso de Programación Paralela, Universidad Nacional de Ingeniería.
Autor: Rodrigo Alonso Vilchez Tello. Profesor: Raul Huarote.

## Requisitos
- Linux con GPU NVIDIA y controlador 580.65 o superior (CUDA 13)
- Python 3.14

## Ejecución del experimento principal

El planificador usa 2019–2024 para calibrar y reserva 2025–2026 para validación.
Cada tamaño de entrada se obtiene mediante muestreo reproducible y proporcional
de las fechas disponibles; no toma prefijos de la serie cronológica. La búsqueda
de reparto incluye todo el intervalo `alfa = 0..1`, desde CPU sola hasta GPU sola.
La calibración cubre `K = 3, 5, 8, 12, 16`; la prueba reserva fechas completas.
El modelo solo selecciona la opción híbrida si su mejora prevista supera dos
veces la variabilidad robusta observada en las mediciones. Si el tamaño de
entrada queda fuera del rango calibrado, se abstiene del híbrido y elige la
mejor alternativa pura CPU/GPU según el modelo.

El costo individual se ajusta como `T_d(N,K) = h_d + N(a_d + b_d K)`.
Para el reparto híbrido se mide el sobrecosto a siete valores de alfa durante
la calibración y se ajusta `I = alfa(1-alfa)(c0 + cN*N/Nmax + cK*K)`. El tiempo
predicho es el máximo de los tiempos CPU/GPU escalados más `I`. En validación
se prueba alfa en pasos de 0,025. La política decide por iteración;
`aplicacion_completa.csv` contrasta esa decisión con el tiempo total de todas
las iteraciones y el empaquetado/carga GPU.

Como comparación adicional, la validación evalúa retrospectivamente un piloto
corto que compara CPU, GPU y tres repartos híbridos (`alfa = 0,5; 0,75; 0,9`)
con el barrido completo. El piloto decide con una medición cronometrada por
opción y usa la variabilidad robusta de calibración como margen de seguridad;
su arrepentimiento se evalúa contra las medianas de las repeticiones completas.
`validacion.csv` separa los resultados del modelo y del piloto, y registra el
costo estimado de cinco calentamientos y cinco mediciones. Este costo se reporta
por separado y no se resta del tiempo de `aplicacion_completa.csv`.

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
python src/descargar.py
python src/planificador.py --reps 11 --output salida_planificador_piloto
```

`--reps` controla las repeticiones por medición (mínimo 3). Para una ejecución
preliminar se puede usar `--reps 3`; para resultados finales se recomienda 11 o
más y repetir el experimento en otra sesión. `--seed` controla el muestreo;
la inicialización k-means++ conserva la semilla 42 del experimento anterior.

El script crea `salida_planificador/` con:

| Archivo | Contenido |
|---|---|
| `modelo.csv`, `modelo.txt`, `interferencia.csv` | Coeficientes, fechas de calibración y ruido medido |
| `calibracion.csv`, `hibridos_calibracion.csv` | Tiempos CPU/GPU y mediciones híbridas usadas en el ajuste |
| `curvas.csv` | Medianas e intervalo intercuartílico para cada reparto probado |
| `validacion.csv` | Modelo y piloto frente al mejor reparto observado |
| `aplicacion_completa.csv` | Tiempo total sobre las ocho fechas, verificación de centroides y comparación contra GPU |

El tiempo de aplicación completa incluye inicialización de centroides y, para
GPU/híbrido, empaquetado y carga inicial de píxeles. La descarga de imágenes,
lectura desde disco y compilación inicial JIT no se incluyen en ese tiempo.

## Reproducción de figuras anteriores

`src/experimentos.py` y `src/figuras.py` regeneran los resultados y figuras del
borrador anterior del artículo en `salida/`. La validación de reparto de ese
script usa prefijos cronológicos y no es la validación independiente del nuevo
experimento; no mezclar sus CSV con `salida_planificador/` ni usarlos para
sostener la nueva conclusión. `src/variantes_gpu.py` reproduce la comparación
de kernels de GPU previamente registrada.

## Estructura
| Ruta | Contenido |
|---|---|
| `src/kmeans.py` | Implementaciones del algoritmo |
| `src/modelo_reparto.py` | Ajuste del modelo de costo y regla conservadora de selección |
| `src/muestreo.py` | Muestreo reproducible por fecha |
| `src/planificador.py` | Calibración, validación temporal y prueba de aplicación completa |
| `src/experimentos.py` | Experimentos y figuras del borrador anterior |
| `src/variantes_gpu.py` | Variantes del kernel de GPU |
| `resultados/` | Mediciones usadas en el artículo |
| `docs/` | Artículo en formato PLOS ONE |

## Pruebas del modelo

```bash
python -m unittest discover -s tests -v
```

La aplicación de cobertura es exploratoria: K-means usa RGB y las clases no
están validadas como categorías de bosque/minería. No interpretar la serie como
una medición validada de deforestación.

## Referencia del borrador anterior

Estos son los resultados históricos del manuscrito anterior, no los resultados
del nuevo planificador. Se conservan como línea base y deben reemplazarse por
los valores medidos en `salida_planificador/` antes de actualizar el artículo.

| Versión | Segmentación completa |
|---|---|
| Secuencial vectorizada | 8,66 s |
| CPU, 12 hilos | 2,12 s |
| GPU | 0,37 s |
| Híbrida | 0,40 s |

El área sin bosque pasó de 144,6 km² (2019) a 214,1 km² (2026). Es una clasificación por color
sin validación de campo e incluye ríos, caminos, poblados y cultivos.

`resultados/variantes_gpu.csv` se transcribió de la salida de consola de la corrida en modo balanceado.
Los tiempos dependen del equipo y varían entre corridas.

Contiene datos modificados de Copernicus Sentinel.
