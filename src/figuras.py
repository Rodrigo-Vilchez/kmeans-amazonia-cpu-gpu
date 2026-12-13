"""Genera las cuatro figuras del articulo. Uso: python src/figuras.py [carpeta_resultados]"""
import sys, csv, numpy as np, matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from PIL import Image
from matplotlib.patches import Patch
R = sys.argv[1] if len(sys.argv) > 1 else "salida"
def rd(n): return np.array([[float(v) if v else np.nan for v in r] for r in list(csv.reader(open(f"{R}/{n}.csv")))[1:]])
def save(n): plt.tight_layout(); plt.savefig(n,dpi=300); plt.close()
fig,ax=plt.subplots(2,2,figsize=(8,7.6))
for j,a in enumerate((2019,2026)):
    ax[0,j].imshow(Image.open(f"{R}/rgb_{a}.jpg")); ax[0,j].set_title(f"{a}, color verdadero")
    ax[1,j].imshow(Image.open(f"{R}/mapa_{a}.png")); ax[1,j].set_title(f"{a}, clases K-means")
for x in ax.ravel(): x.axis("off")
col=[(230,25,75),(60,180,75),(255,225,25),(0,130,200),(245,130,48)]
fig.legend(handles=[Patch(color=np.array(c)/255,label=f"Clase {i}") for i,c in enumerate(col)],loc="lower center",ncol=5,frameon=False)
plt.tight_layout(rect=(0,.04,1,1)); plt.savefig(f"{R}/Fig3.png",dpi=250); plt.close()
s=rd("serie"); plt.figure(figsize=(6.5,3.4)); plt.plot(s[:,0],s[:,-1],"o-")
for x,y in zip(s[:,0],s[:,-1]): plt.annotate(f"{y:.0f}",(x,y),textcoords="offset points",xytext=(0,7),ha="center",fontsize=8)
plt.ylim(0,240); plt.xlabel("Año"); plt.ylabel("Área sin bosque (km²)"); plt.grid(alpha=.3); save(f"{R}/Fig4.png")
h=rd("hilos"); k=rd("clases_k")
fig,ax=plt.subplots(1,2,figsize=(8,3.3))
ax[0].plot(h[:,0],h[:,2],"o-",label="Medida"); ax[0].plot(h[:,0],h[:,0],"--",label="Ideal"); ax[0].set_xlabel("Hilos de CPU"); ax[0].set_ylabel("Aceleración"); ax[0].set_title("A"); ax[0].legend()
for i,l,m in ((1,"Secuencial","o"),(2,"CPU, 12 hilos","s"),(3,"GPU","^")): ax[1].plot(k[:,0],k[:,i]*1000,m+"-",label=l)
ax[1].set_yscale("log"); ax[1].set_xlabel("Número de clases (K)"); ax[1].set_ylabel("Tiempo por iteración (ms)"); ax[1].set_title("B"); ax[1].legend(fontsize=8)
for x in ax: x.grid(alpha=.3)
save(f"{R}/Fig1.png")
c=rd("curvas"); v=rd("validacion")
fig,ax=plt.subplots(2,2,figsize=(8,6))
for x,f,l in zip(ax.ravel(),v,"ABCD"):
    d=c[(c[:,0]==f[0])&(c[:,1]==f[1])]; d=d[np.argsort(d[:,2])]
    x.plot(d[:,2],d[:,3]*1000,"o-",ms=3,label="Medido"); x.plot(d[:,2],d[:,4]*1000,"--",label="Modelo 1"); x.plot(d[:,2],d[:,5]*1000,"-.",label="Modelo 2")
    x.axvline(f[4],color="green",ls=":",label="Adaptativo")
    x.set_title(f"{l}. N = {f[0]/1e6:.1f} millones, K = {int(f[1])}",fontsize=10); x.set_xlabel("Fracción asignada a la GPU (α)"); x.set_ylabel("Tiempo (ms)"); x.grid(alpha=.3)
ax[0,0].legend(fontsize=8); save(f"{R}/Fig2.png")
