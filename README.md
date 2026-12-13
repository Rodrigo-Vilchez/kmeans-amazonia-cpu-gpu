# Segmentación paralela CPU-GPU de imágenes satelitales en la Amazonía peruana

K-means sobre ocho imágenes Sentinel-2 (2019–2026) de La Pampa, Madre de Dios
(42,5 millones de píxeles), en versiones secuencial, CPU multinúcleo, GPU (CUDA) e híbrida,
con dos modelos de reparto de trabajo entre CPU y GPU y un método adaptativo.

Proyecto del curso de Programación Paralela, Universidad Nacional de Ingeniería.
Autor: Rodrigo Alonso Vilchez Tello. Profesor: Raul Huarote.

## Requisitos
- Linux con GPU NVIDIA y controlador 580.65 o superior (CUDA 13)
- Python 3.14

## Ejecución
```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
python src/descargar.py        # crea imagenes/
python src/experimentos.py     # crea salida/
python src/figuras.py          # figuras en salida/
python src/variantes_gpu.py    # comparación de kernels
```

## Estructura
| Ruta | Contenido |
|---|---|
| `src/kmeans.py` | Implementaciones del algoritmo |
| `src/experimentos.py` | Mediciones, modelos y cambio de cobertura |
| `src/variantes_gpu.py` | Variantes del kernel de GPU |
| `resultados/` | Mediciones usadas en el artículo |
| `docs/` | Artículo en formato PLOS ONE |

## Resultados principales (K = 5, Ryzen 7 7445HS y RTX 3050 6 GB)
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
