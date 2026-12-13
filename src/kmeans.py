"""K-means sobre pixeles RGB: secuencial, CPU multinucleo, GPU (CUDA) e hibrido."""
import time
import numpy as np
import numba
from numba import cuda, njit, prange

MAXK = 16          # maximo de clases admitido por la GPU
TAM_ACC = 64       # MAXK * 4: la memoria local de la GPU exige un tamano constante
BLOQUE = 256       # hilos de GPU por bloque
LOTE = 1024        # pixeles por lote en CPU, para que el compilador vectorice


# ---------- CPU ----------
@njit(nogil=True, fastmath=True, error_model="numpy", boundscheck=False)
def bloque_cpu(X, C, ini, fin, acc):
    """Asigna los pixeles [ini, fin) y acumula sumas (R, G, B) y conteo por clase."""
    r = np.empty(LOTE, np.float32)
    g = np.empty(LOTE, np.float32)
    b = np.empty(LOTE, np.float32)
    dmin = np.empty(LOTE, np.float32)
    clase = np.empty(LOTE, np.int32)
    for i0 in range(ini, fin, LOTE):
        m = min(LOTE, fin - i0)
        Y = X[i0:i0 + m]
        for i in range(m):
            r[i], g[i], b[i] = Y[i, 0], Y[i, 1], Y[i, 2]
            dmin[i], clase[i] = 1e30, 0
        for k in range(C.shape[0]):
            cr, cg, cb = C[k, 0], C[k, 1], C[k, 2]
            kk = np.int32(k)
            for i in range(m):
                dr, dg, db = r[i] - cr, g[i] - cg, b[i] - cb
                d = dr * dr + dg * dg + db * db
                clase[i] = kk if d < dmin[i] else clase[i]
                dmin[i] = d if d < dmin[i] else dmin[i]
        for i in range(m):
            j = clase[i]
            acc[j, 0] += Y[i, 0]
            acc[j, 1] += Y[i, 1]
            acc[j, 2] += Y[i, 2]
            acc[j, 3] += 1


def paso_sec(X, C):
    acc = np.zeros((C.shape[0], 4), np.int64)
    bloque_cpu(X, C, 0, X.shape[0], acc)
    return acc


@njit(parallel=True)
def _paralelo(X, C, p):
    partes = np.zeros((p, C.shape[0], 4), np.int64)     # acumuladores por hilo
    n = X.shape[0]
    for t in prange(p):
        bloque_cpu(X, C, t * n // p, (t + 1) * n // p, partes[t])
    return partes


def paso_cpu(X, C):
    return _paralelo(X, C, numba.get_num_threads()).sum(axis=0)


# ---------- GPU ----------
@cuda.jit(fastmath=True)
def kernel_gpu(P, C, total, n):
    """Pixeles empaquetados en 32 bits; reduccion atomica dentro de la GPU."""
    t = cuda.grid(1)
    hilos = cuda.gridsize(1)
    K = C.shape[0]
    acc = cuda.local.array(TAM_ACC, np.int32)
    for j in range(K * 4):
        acc[j] = 0
    for i in range(t, n, hilos):
        v = P[i]
        R = v & 255
        G = (v >> 8) & 255
        B = (v >> 16) & 255
        r, g, b = np.float32(R), np.float32(G), np.float32(B)
        mejor = 0
        dmin = np.float32(1e30)
        for k in range(K):
            dr, dg, db = r - C[k, 0], g - C[k, 1], b - C[k, 2]
            d = dr * dr + dg * dg + db * db
            if d < dmin:
                mejor = k
                dmin = d
        acc[mejor * 4] += R
        acc[mejor * 4 + 1] += G
        acc[mejor * 4 + 2] += B
        acc[mejor * 4 + 3] += 1
    for j in range(K * 4):
        cuda.atomic.add(total, j, np.int64(acc[j]))


def empaquetar(X):
    return (X[:, 0].astype(np.uint32) | (X[:, 1].astype(np.uint32) << 8)
            | (X[:, 2].astype(np.uint32) << 16))


class GPU:
    """Sube los pixeles una sola vez y repite pasos sobre ellos."""
    CANDIDATOS = (2048, 4096, 8192, 16384, 32768)

    def __init__(self, X):
        self.n = X.shape[0]
        self.P = cuda.to_device(empaquetar(X))
        self.hilos = {}                      # mejor numero de hilos para cada K

    def ajustar_hilos(self, C, rep=7):
        tiempos = {}
        for h in self.CANDIDATOS:
            self.hilos[len(C)] = h
            self.paso(C)
            v = []
            for _ in range(rep):
                ini = time.perf_counter()
                self.paso(C)
                v.append(time.perf_counter() - ini)
            tiempos[h] = float(np.median(v))
        self.hilos[len(C)] = min(tiempos, key=tiempos.get)
        return self.hilos[len(C)]

    def lanzar(self, C, n=None):
        """Inicia el calculo sin esperar a que termine."""
        assert C.shape[0] <= MAXK
        n = self.n if n is None else n
        self.K = C.shape[0]
        self.total = cuda.to_device(np.zeros(self.K * 4, np.int64))
        self.dC = cuda.to_device(C)
        bloques = self.hilos.get(self.K, 16384) // BLOQUE
        kernel_gpu[bloques, BLOQUE](self.P, self.dC, self.total, n)

    def recoger(self):
        return self.total.copy_to_host().reshape(self.K, 4)

    def paso(self, C, n=None):
        self.lanzar(C, n)
        return self.recoger()


# ---------- Hibrido ----------
def paso_hibrido(gpu, X, C, alfa):
    """La GPU procesa la fraccion alfa de los pixeles y la CPU el resto, a la vez."""
    corte = int(round(alfa * X.shape[0]))
    if corte == 0:
        return paso_cpu(X, C)
    gpu.lanzar(C, corte)
    acc_cpu = paso_cpu(X[corte:], C) if corte < X.shape[0] else 0
    return gpu.recoger() + acc_cpu


# ---------- Algoritmo ----------
def iniciales(X, K, semilla=42):
    """k-means++ sobre una muestra, con semilla fija."""
    rng = np.random.default_rng(semilla)
    m = X[rng.choice(len(X), min(20000, len(X)), replace=False)].astype(np.float32)
    C = [m[rng.integers(len(m))]]
    for _ in range(1, K):
        d = np.min([((m - c) ** 2).sum(1) for c in C], axis=0).astype(np.float64)
        C.append(m[rng.choice(len(m), p=d / d.sum())])
    return np.array(C, np.float32)


def nuevos_centroides(acc, C):
    n = acc[:, 3:4]
    return np.where(n > 0, acc[:, :3] / np.maximum(n, 1), C).astype(np.float32)


def ajustar(paso, C, max_iter=100, tol=0.01):
    for it in range(1, max_iter + 1):
        nuevo = nuevos_centroides(paso(C), C)
        cambio = np.abs(nuevo - C).max()
        C = nuevo
        if cambio < tol:
            break
    return C, it


@njit(parallel=True)
def etiquetar(X, C):
    y = np.empty(X.shape[0], np.uint8)
    for i in prange(X.shape[0]):
        mejor, dmin = 0, np.float32(1e30)
        for k in range(C.shape[0]):
            dr = np.float32(X[i, 0]) - C[k, 0]
            dg = np.float32(X[i, 1]) - C[k, 1]
            db = np.float32(X[i, 2]) - C[k, 2]
            d = dr * dr + dg * dg + db * db
            if d < dmin:
                mejor, dmin = k, d
        y[i] = mejor
    return y
