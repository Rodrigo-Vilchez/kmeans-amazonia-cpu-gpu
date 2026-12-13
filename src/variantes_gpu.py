"""Compara las variantes del kernel de GPU (Tabla 1). Todas deben coincidir con la CPU."""
import os, time, csv, subprocess, warnings
import numpy as np
from PIL import Image
from kmeans import *
warnings.filterwarnings("ignore", message="Grid size")

@cuda.jit
def k_base(X, C, partes, n):
    t = cuda.grid(1)
    hilos = cuda.gridsize(1)
    K = C.shape[0]
    acc = cuda.local.array(TAM_ACC, np.int64)
    for j in range(MAXK * 4):
        acc[j] = 0
    for i in range(t, n, hilos):
        r, g, b = np.float32(X[i, 0]), np.float32(X[i, 1]), np.float32(X[i, 2])
        mejor = 0
        dmin = np.float32(1e30)
        for k in range(K):
            dr, dg, db = r - C[k, 0], g - C[k, 1], b - C[k, 2]
            d = dr * dr + dg * dg + db * db
            if d < dmin:
                mejor = k
                dmin = d
        acc[mejor * 4] += X[i, 0]
        acc[mejor * 4 + 1] += X[i, 1]
        acc[mejor * 4 + 2] += X[i, 2]
        acc[mejor * 4 + 3] += 1
    for j in range(K * 4):
        partes[t, j] = acc[j]

@cuda.jit(fastmath=True)
def k_int32(X, C, partes, n):               # V2: acumuladores de 32 bits
    t = cuda.grid(1); hilos = cuda.gridsize(1); K = C.shape[0]
    acc = cuda.local.array(TAM_ACC, np.int32)
    for j in range(K * 4):
        acc[j] = 0
    for i in range(t, n, hilos):
        r, g, b = np.float32(X[i, 0]), np.float32(X[i, 1]), np.float32(X[i, 2])
        mejor = 0; dmin = np.float32(1e30)
        for k in range(K):
            dr, dg, db = r - C[k, 0], g - C[k, 1], b - C[k, 2]
            d = dr * dr + dg * dg + db * db
            if d < dmin:
                mejor = k; dmin = d
        acc[mejor * 4] += X[i, 0]; acc[mejor * 4 + 1] += X[i, 1]
        acc[mejor * 4 + 2] += X[i, 2]; acc[mejor * 4 + 3] += 1
    for j in range(K * 4):
        partes[t, j] = acc[j]

@cuda.jit(fastmath=True)
def k_pack(P, C, partes, n):                # V3: pixel empaquetado en 32 bits
    t = cuda.grid(1); hilos = cuda.gridsize(1); K = C.shape[0]
    acc = cuda.local.array(TAM_ACC, np.int32)
    for j in range(K * 4):
        acc[j] = 0
    for i in range(t, n, hilos):
        v = P[i]
        R = v & 255; G = (v >> 8) & 255; B = (v >> 16) & 255
        r, g, b = np.float32(R), np.float32(G), np.float32(B)
        mejor = 0; dmin = np.float32(1e30)
        for k in range(K):
            dr, dg, db = r - C[k, 0], g - C[k, 1], b - C[k, 2]
            d = dr * dr + dg * dg + db * db
            if d < dmin:
                mejor = k; dmin = d
        acc[mejor * 4] += R; acc[mejor * 4 + 1] += G
        acc[mejor * 4 + 2] += B; acc[mejor * 4 + 3] += 1
    for j in range(K * 4):
        partes[t, j] = acc[j]

@cuda.jit(fastmath=True)
def k_atom(P, C, total, n):                 # V4: ademas, reduccion dentro de la GPU
    t = cuda.grid(1); hilos = cuda.gridsize(1); K = C.shape[0]
    acc = cuda.local.array(TAM_ACC, np.int32)
    for j in range(K * 4):
        acc[j] = 0
    for i in range(t, n, hilos):
        v = P[i]
        R = v & 255; G = (v >> 8) & 255; B = (v >> 16) & 255
        r, g, b = np.float32(R), np.float32(G), np.float32(B)
        mejor = 0; dmin = np.float32(1e30)
        for k in range(K):
            dr, dg, db = r - C[k, 0], g - C[k, 1], b - C[k, 2]
            d = dr * dr + dg * dg + db * db
            if d < dmin:
                mejor = k; dmin = d
        acc[mejor * 4] += R; acc[mejor * 4 + 1] += G
        acc[mejor * 4 + 2] += B; acc[mejor * 4 + 3] += 1
    for j in range(K * 4):
        cuda.atomic.add(total, j, np.int64(acc[j]))

def estado():
    try:
        e = subprocess.run(["nvidia-smi", "--query-gpu=clocks.sm,power.draw,temperature.gpu",
                            "--format=csv,noheader"], capture_output=True, text=True).stdout.strip()
        m = subprocess.run(["powerprofilesctl", "get"], capture_output=True, text=True).stdout.strip()
        return f"modo={m} | reloj, potencia, temperatura: {e}"
    except Exception:
        return "estado no disponible"

X = np.ascontiguousarray(np.concatenate(
    [np.array(Image.open(f"imagenes/{a}.png").convert("RGB")).reshape(-1, 3) for a in range(2019, 2027)]))
N = len(X)
P = (X[:, 0].astype(np.uint32) | (X[:, 1].astype(np.uint32) << 8) | (X[:, 2].astype(np.uint32) << 16))
dX, dP = cuda.to_device(X), cuda.to_device(P)

def hacer(variante, K, hilos):
    bloques = hilos // 256
    if variante == "V4":
        cero = np.zeros(K * 4, np.int64)
        def paso(C):
            tot = cuda.to_device(cero)
            k_atom[bloques, 256](dP, cuda.to_device(C), tot, N)
            return tot.copy_to_host().reshape(K, 4)
    else:
        kern, datos, ancho, tipo = {"V1": (k_base, dX, MAXK * 4, np.int64),
                                    "V2": (k_int32, dX, K * 4, np.int32),
                                    "V3": (k_pack, dP, K * 4, np.int32)}[variante]
        partes = cuda.device_array((hilos, ancho), tipo)
        def paso(C):
            kern[bloques, 256](datos, cuda.to_device(C), partes, N)
            return partes.copy_to_host().sum(axis=0, dtype=np.int64)[:K * 4].reshape(K, 4)
    return paso

filas = []
print(estado())
for K in (5, 12):
    C = iniciales(X, K)
    ref = paso_cpu(X, C)
    print(f"\nK={K}, {N:,} pixeles")
    for variante in ("V1", "V2", "V3", "V4"):
        for hilos in (4096, 16384, 65536):
            paso = hacer(variante, K, hilos)
            assert np.array_equal(paso(C), ref), f"{variante} da un resultado distinto"
            t = []
            for _ in range(15):
                ini = time.perf_counter(); paso(C); t.append(time.perf_counter() - ini)
            ms = float(np.median(t)) * 1000
            filas.append([variante, K, hilos, ms])
            print(f"  {variante} hilos={hilos:<6} {ms:7.2f} ms")
print("\n" + estado())
os.makedirs("salida", exist_ok=True)
with open("salida/variantes_gpu.csv", "w", newline="") as f:
    w = csv.writer(f); w.writerow(["variante", "K", "hilos", "ms"]); w.writerows(filas)
