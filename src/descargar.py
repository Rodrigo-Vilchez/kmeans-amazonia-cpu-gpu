"""Descarga las ocho imagenes Sentinel-2 usadas en el articulo (fechas fijas)."""
import os
import numpy as np
import rasterio
from PIL import Image
from pystac_client import Client
from rasterio.enums import Resampling
from rasterio.transform import from_origin
from rasterio.vrt import WarpedVRT
from rasterio.warp import transform_bounds

FECHAS = ["2019-08-08", "2020-08-27", "2021-07-23", "2022-06-13",
          "2023-06-03", "2024-07-17", "2025-08-31", "2026-08-26"]
BBOX = [-70.10, -13.08, -69.88, -12.88]      # La Pampa, Madre de Dios
CRS = "EPSG:32719"                           # UTM 19S

x0, y0, x1, y1 = transform_bounds("EPSG:4326", CRS, *BBOX)
ANCHO, ALTO = int((x1 - x0) // 10), int((y1 - y0) // 10)    # 10 m por pixel
REJILLA = from_origin(x0, y1, 10, 10)


def leer(url):
    """Recorta una toma a la rejilla comun."""
    with rasterio.open(url) as src:
        with WarpedVRT(src, crs=CRS, transform=REJILLA, width=ANCHO, height=ALTO,
                       resampling=Resampling.bilinear) as vrt:
            return vrt.read([1, 2, 3])


def main():
    os.makedirs("imagenes", exist_ok=True)
    api = Client.open("https://earth-search.aws.element84.com/v1")
    for fecha in FECHAS:
        tomas = list(api.search(collections=["sentinel-2-l2a"], bbox=BBOX,
                                datetime=fecha).items())
        if not tomas:
            raise SystemExit(f"No hay tomas para {fecha}")
        mosaico = None
        for toma in tomas:                   # une las tomas del mismo dia
            a = leer(toma.assets["visual"].href)
            mosaico = a if mosaico is None else np.where(mosaico == 0, a, mosaico)
        Image.fromarray(np.moveaxis(mosaico, 0, -1)).save(f"imagenes/{fecha[:4]}.png")
        print(f"{fecha}  {ANCHO}x{ALTO}  vacios: {(mosaico.max(axis=0) == 0).mean():.1%}")


if __name__ == "__main__":
    main()
