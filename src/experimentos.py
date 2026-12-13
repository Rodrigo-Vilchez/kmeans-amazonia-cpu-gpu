"""Reproduce las mediciones del articulo: escalabilidad, modelos de reparto y cobertura."""
import os, csv, time, warnings
import numpy as np
import numba
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from PIL import Image
from kmeans import *
warnings.filterwarnings("ignore", message="Grid size")

REP = 11
ANIOS = list(range(2019, 2027))
K_CAL, K_VAL = (3, 8, 16), (5, 12)          # validacion: casos NO usados al calibrar
SAL = "salida"
os.makedirs(SAL, exist_ok=True)
LOG = open(f"{SAL}/resumen.txt", "w")
def p(*a):
    print(*a, flush=True); print(*a, file=LOG, flush=True)
def guardar(nombre, cab, filas):
    with open(f"{SAL}/{nombre}.csv", "w", newline="") as f:
        w = csv.writer(f); w.writerow(cab); w.writerows(filas)

imgs = [np.array(Image.open(f"imagenes/{a}.png").convert("RGB")) for a in ANIOS]
alto, ancho, _ = imgs[0].shape
X = np.ascontiguousarray(np.concatenate([i.reshape(-1, 3) for i in imgs]))
N = len(X); MAXH = numba.config.NUMBA_NUM_THREADS
p(f"{len(ANIOS)} fechas, {N:,} pixeles, {MAXH} hilos")
gpu = GPU(X)
C = {k: iniciales(X, k) for k in set(K_CAL + K_VAL)}
def paso_gpu(k, n):
    return gpu.paso(C[k], n)
def paso_hib(k, n, a):
    numba.set_num_threads(MAXH)
    corte = int(round(a * n))
    if corte == 0: return paso_cpu(X[:n], C[k])
    gpu.lanzar(C[k], corte)
    cpu_ = paso_cpu(X[corte:n], C[k]) if corte < n else 0
    return gpu.recoger() + cpu_
def cpu(k, n, h=MAXH):
    numba.set_num_threads(h); return paso_cpu(X[:n], C[k])

def medir(casos, rep=REP):
    t = {c: [] for c in casos}
    for r in range(rep):
        print(f"   repeticion {r+1}/{rep}", end="\r", flush=True)
        for c, f in casos.items():
            f(); ini = time.perf_counter(); f()
            t[c].append(time.perf_counter() - ini)
    print(" " * 30, end="\r")
    return {c: float(np.median(v)) for c, v in t.items()}

for k in C:                                  # compilacion y comprobacion
    ref = paso_sec(X[:100000], C[k])
    assert np.array_equal(ref, cpu(k, min(N, 100000))), "CPU difiere"
    assert np.array_equal(ref, paso_gpu(k, min(N, 100000))), "GPU difiere"

p("\n0) Ajuste de la GPU")
for k in sorted(C):
    p(f"   K={k:<3} hilos GPU = {gpu.ajustar_hilos(C[k])}")

p("\n1) Hilos (K=5, todos los pixeles)")
hilos = [h for h in (1, 2, 4, 6, 8, 10, 12) if h <= MAXH]
casos = {"sec": lambda: paso_sec(X, C[5])}
casos.update({h: (lambda h=h: cpu(5, N, h)) for h in hilos})
r = medir(casos)
filas = []
for h in hilos:
    s = r["sec"] / r[h]
    filas.append([h, r[h], s, s / h, (1/s - 1/h) / (1 - 1/h) if h > 1 else ""])
    p(f"   p={h:<3}{r[h]*1000:8.1f} ms  S={s:5.2f}  E={s/h:.2f}")
guardar("hilos", ["hilos", "t_s", "aceleracion", "eficiencia", "karp_flatt"], filas)

p("\n2) Numero de clases (todos los pixeles)")
casos = {}
for k in sorted(C):
    casos[("sec", k)] = lambda k=k: paso_sec(X, C[k])
    casos[("cpu", k)] = lambda k=k: cpu(k, N)
    casos[("gpu", k)] = lambda k=k: paso_gpu(k, N)
r = medir(casos)
filas = []
for k in sorted(C):
    s, c, g = r[("sec", k)], r[("cpu", k)], r[("gpu", k)]
    filas.append([k, s, c, g, s / c, s / g])
    p(f"   K={k:<3} sec {s*1000:7.1f}  cpu {c*1000:6.1f} (S={s/c:4.1f})  gpu {g*1000:6.1f} ms (S={s/g:4.1f})")
guardar("clases_k", ["K", "t_sec", "t_cpu", "t_gpu", "S_cpu", "S_gpu"], filas)

p("\n3) Calibracion del modelo t = h + N(a + bK)")
tam_cal = [N // 16, N // 8, N // 2, N]
casos = {}
for k in K_CAL:
    for n in tam_cal:
        casos[("cpu", n, k)] = lambda n=n, k=k: cpu(k, n)
        casos[("gpu", n, k)] = lambda n=n, k=k: paso_gpu(k, n)
r = medir(casos)
par = {}
for d in ("cpu", "gpu"):
    pts = [(n, k, t) for (m, n, k), t in r.items() if m == d]
    n_, k_, t_ = map(lambda v: np.array(v, float), zip(*pts))
    A = np.c_[np.ones_like(n_), n_, n_ * k_] / t_[:, None]
    h, a, b = np.linalg.lstsq(A, np.ones_like(t_), rcond=None)[0]
    if h < 0:
        h = 0.0; a, b = np.linalg.lstsq(A[:, 1:], np.ones_like(t_), rcond=None)[0]
    par[d] = (h, a, b)
    p(f"   {d}: h={h*1000:.3f} ms  a={a*1e9:.4f} ns  b={b*1e9:.4f} ns")
    guardar(f"calibracion_{d}", ["N", "K", "t"], pts)
def t_px(d, k): return par[d][1] + par[d][2] * k
def modelo(n, k, a):
    tc, tg = par["cpu"][0] + (1-a)*n*t_px("cpu", k), par["gpu"][0] + a*n*t_px("gpu", k)
    return tc if a == 0 else tg if a == 1 else max(tc, tg)
def modelo_d(n, k, a):
    """Modelo 2: la CPU paga un costo fijo delta cuando trabaja a la vez que la GPU."""
    if a in (0, 1): return modelo(n, k, a)
    return max(par["gpu"][0] + a*n*t_px("gpu", k), par["cpu"][0] + DELTA + (1-a)*n*t_px("cpu", k))
def alfa_d(n, k):
    tc, tg = t_px("cpu", k), t_px("gpu", k)
    return float(np.clip((n*tc + par["cpu"][0] + DELTA - par["gpu"][0]) / (n*(tc+tg)), 0, 1))
def alfa_modelo(n, k):
    tc, tg = t_px("cpu", k), t_px("gpu", k)
    return float(np.clip((n*tc + par["cpu"][0] - par["gpu"][0]) / (n*(tc+tg)), 0, 1))

def adaptativo(n, k, iters=12):
    """Mide cada procesador mientras trabajan juntos y corrige el reparto."""
    a, traza = 0.5, [0.5]
    ini, fin = cuda.event(), cuda.event()
    numba.set_num_threads(MAXH)
    for _ in range(iters):
        corte = int(round(a * n))
        ini.record(); gpu.lanzar(C[k], corte); fin.record()
        t0 = time.perf_counter(); paso_cpu(X[corte:n], C[k]); t_c = time.perf_counter() - t0
        gpu.recoger(); fin.synchronize()
        t_g = cuda.event_elapsed_time(ini, fin) / 1000
        tc, tg = t_c / (n - corte), t_g / corte
        obj = np.clip(tc / (tc + tg), 0.05, 0.95)
        a = float(0.5*a + 0.5*obj); traza.append(a)
    return float(np.median(traza[-4:])), traza

casos = {(n, k): (lambda n=n, k=k: paso_hib(k, n, 0.5)) for k in K_CAL for n in tam_cal[1:]}
r = medir(casos)
difs = [t - (par["cpu"][0] + 0.5*n*t_px("cpu", k)) for (n, k), t in r.items()]
DELTA = max(float(np.median(difs)), 0.0)
p(f"   delta={DELTA*1000:.3f} ms (rango {min(difs)*1000:.2f} a {max(difs)*1000:.2f})")
guardar("delta", ["N", "K", "t_alfa05", "dif"], [[n, k, t, d] for ((n, k), t), d in zip(r.items(), difs)])

p("\n4) Validacion con casos nuevos")
rejilla = [round(float(v), 3) for v in np.arange(0.5, 1.001, 0.025)]
curvas, resumen, trazas = [], [], []
for k in K_VAL:
    for n in (N // 4, 3 * N // 4):
        am = alfa_modelo(n, k)
        aa, traza = adaptativo(n, k)
        trazas += [[n, k, i, v] for i, v in enumerate(traza)]
        ad = alfa_d(n, k)
        alfas = sorted(set(rejilla + [am, aa, ad]))
        r = medir({a: (lambda a=a: paso_hib(k, n, a)) for a in alfas})
        for a in alfas:
            curvas.append([n, k, a, r[a], modelo(n, k, a), modelo_d(n, k, a)])
        mejor = min(alfas, key=r.get)
        err = np.mean([abs(modelo(n, k, a) - r[a]) / r[a] for a in alfas]) * 100
        err_d = np.mean([abs(modelo_d(n, k, a) - r[a]) / r[a] for a in alfas]) * 100
        fila = [n, k, mejor, am, aa, r[mejor], r[am], r[aa], r[1.0], err, ad, r[ad], err_d]
        resumen.append(fila)
        p(f"   N={n:,} K={k}: error modelo {err:.1f}% | alfa mejor {mejor:.3f}, modelo {am:.3f}, adaptativo {aa:.3f}")
        p(f"      modelo 2: error {err_d:.1f}% | alfa {ad:.3f} | {r[ad]*1000:.2f} ms")
        p(f"      ms: mejor {r[mejor]*1000:.2f}  modelo {r[am]*1000:.2f}  adaptativo {r[aa]*1000:.2f}  solo GPU {r[1.0]*1000:.2f}")
guardar("curvas", ["N", "K", "alfa", "t_medido", "t_modelo", "t_modelo2"], curvas)
guardar("validacion", ["N", "K", "alfa_mejor", "alfa_modelo", "alfa_adapt", "t_mejor", "t_modelo_a",
                       "t_adapt", "t_solo_gpu", "error_pct", "alfa_m2", "t_m2", "error_m2"], resumen)
guardar("trazas", ["N", "K", "iteracion", "alfa"], trazas)

p("\n5) Segmentacion completa de las 8 fechas (K=5)")
a5 = alfa_d(N, 5)
versiones = {"secuencial": lambda c: paso_sec(X, c),
             "cpu": lambda c: paso_cpu(X, c),
             "gpu": None,
             "hibrida": None}
def solo_gpu(c):
    return gpu.paso(c)
def hib(c):
    corte = int(round(a5 * N))
    gpu.lanzar(c, corte); r_ = paso_cpu(X[corte:], c)
    return gpu.recoger() + r_
versiones["gpu"], versiones["hibrida"] = solo_gpu, hib
numba.set_num_threads(MAXH)
filas, cent = [], {}
for nom, f in versiones.items():
    ts = []
    for _ in range(3):
        t0 = time.perf_counter(); cent[nom], it = ajustar(f, C[5]); ts.append(time.perf_counter() - t0)
    filas.append([nom, float(np.median(ts)), it])
    p(f"   {nom:11s}{np.median(ts):8.3f} s  {it} iteraciones")
p("   Resultados identicos:", all(np.allclose(cent["secuencial"], c, atol=1e-3) for c in cent.values()))
guardar("completo", ["version", "t_s", "iteraciones"], filas)

c5 = cent["secuencial"]; c5 = c5[np.argsort(c5.sum(1))]
COL = np.array([[230,25,75],[60,180,75],[255,225,25],[0,130,200],[245,130,48]], np.uint8)
serie = []
for anio, im in zip(ANIOS, imgs):
    y = etiquetar(np.ascontiguousarray(im.reshape(-1, 3)), c5)
    pct = np.bincount(y, minlength=5) / len(y) * 100
    km2 = (100 - pct[0]) / 100 * len(y) * 1e-4
    serie.append([anio] + pct.round(2).tolist() + [round(float(100 - pct[0]), 2), round(float(km2), 1)])
    Image.fromarray(COL[y].reshape(alto, ancho, 3)).resize((ancho//2, alto//2), Image.NEAREST).save(f"{SAL}/mapa_{anio}.png")
    Image.fromarray(im).resize((ancho//2, alto//2)).save(f"{SAL}/rgb_{anio}.jpg", quality=90)
    p(f"   {anio}: sin bosque {100-pct[0]:5.1f}%  ({km2:.1f} km2)")
guardar("serie", ["anio"] + [f"clase_{i}" for i in range(5)] + ["sin_bosque_pct", "sin_bosque_km2"], serie)
guardar("centroides", ["R", "G", "B"], c5.round(2).tolist())

def fin_fig(nombre, xl, yl):
    plt.xlabel(xl); plt.ylabel(yl); plt.grid(alpha=.3); plt.tight_layout()
    plt.savefig(f"{SAL}/{nombre}.png", dpi=300); plt.close()
plt.figure(figsize=(6, 4))
plt.plot(ANIOS, [f[-1] for f in serie], "o-"); fin_fig("fig_serie", "Anio", "Area sin bosque (km2)")
fig, ejes = plt.subplots(2, 2, figsize=(9, 6.5))
for ax, f in zip(ejes.ravel(), resumen):
    d = np.array([c[2:] for c in curvas if c[0] == f[0] and c[1] == f[1]])
    ax.plot(d[:, 0], d[:, 1]*1000, "o-", ms=3, label="Medido")
    ax.plot(d[:, 0], d[:, 2]*1000, "--", label="Modelo 1")
    ax.plot(d[:, 0], d[:, 3]*1000, "-.", label="Modelo 2")
    ax.axvline(f[4], color="green", ls=":", label="Adaptativo")
    ax.set_title(f"N={f[0]/1e6:.1f} M, K={f[1]}"); ax.set_xlabel("Fraccion GPU"); ax.set_ylabel("ms"); ax.grid(alpha=.3)
ejes[0, 0].legend(); plt.tight_layout(); plt.savefig(f"{SAL}/fig_validacion.png", dpi=300); plt.close()
LOG.close()
print(f"\nListo. Resultados en {SAL}/")
