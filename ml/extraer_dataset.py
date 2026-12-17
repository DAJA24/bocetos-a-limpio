# -*- coding: utf-8 -*-
"""
=============================================================================
 PASO 1 DEL ML: SACAR LOS DATOS DE LOS PLANOS REALES
=============================================================================
 Recorre la carpeta con los planos unifilares en PDF (uno por cuadro, una
 subcarpeta por obra) y saca dos ficheros:

   datos/planos.json   el árbol de cada cuadro (IGA, diferenciales, circuitos
                       y rótulos). Es también el ARCHIVO que carga seed.py en
                       SQLite y Qdrant.
   datos/cuadros.csv   una fila de números por cuadro (ml/caracteristicas.py)
                       con el tipo y el IGA: lo que usan los modelos.

 Los planos son de clientes y NO van en el repositorio. Lo que sale de aquí no
 lleva direcciones ni nombres: cada obra pasa a ser "Obra 001", "Obra 002"...
 (la obra hace falta para separar train y test sin mezclar cuadros de la misma
 obra, ver entrenar_tipo.py).

 Uso:  python -m ml.extraer_dataset "D:\\carpeta\\de\\planos"   (o PLANOS_DIR en .env)
=============================================================================
"""
import json
import os
import sys
from collections import Counter

import pandas as pd
from dotenv import load_dotenv

from ml.caracteristicas import rasgos
from ml.lector_planos import leer_plano

load_dotenv()
RAIZ = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CARPETA_PLANOS = sys.argv[1] if len(sys.argv) > 1 else os.getenv("PLANOS_DIR", "")
SALIDA_JSON = os.path.join(RAIZ, "datos", "planos.json")
SALIDA_CSV = os.path.join(RAIZ, "datos", "cuadros.csv")

if not os.path.isdir(CARPETA_PLANOS):
    sys.exit("Indica la carpeta de planos: python -m ml.extraer_dataset <carpeta> (o PLANOS_DIR en .env)")

# 1. Leer todos los PDF, obra por obra
obras = sorted(d for d in os.listdir(CARPETA_PLANOS) if os.path.isdir(os.path.join(CARPETA_PLANOS, d)))
cuadros, errores = [], []
for n_obra, obra in enumerate(obras, start=1):
    carpeta = os.path.join(CARPETA_PLANOS, obra)
    for dirpath, _, ficheros in os.walk(carpeta):
        for f in sorted(ficheros):
            if not f.lower().endswith(".pdf"):
                continue
            try:
                plano = leer_plano(os.path.join(dirpath, f))
            except Exception as e:      # un PDF roto no para la extracción, pero se cuenta
                errores.append(f"{f}: {e}")
                continue
            cuadros.append({"id": len(cuadros) + 1, "obra": f"Obra {n_obra:03d}", **plano})

# 2. Guardar el árbol de cada cuadro
with open(SALIDA_JSON, "w", encoding="utf-8") as fh:
    json.dump(cuadros, fh, ensure_ascii=False, indent=1)

# 3. Una fila de números por cuadro
filas = []
for c in cuadros:
    # iga_A vale 0 si el cuadro no lleva IGA: para la regresión se filtra (iga_A > 0)
    filas.append({"id": c["id"], "obra": c["obra"], "tipo": c["tipo"], **rasgos(c)})
df = pd.DataFrame(filas)
df.to_csv(SALIDA_CSV, index=False, encoding="utf-8")

# 4. Resumen
circuitos = [x for c in cuadros for x in c["sin_diferencial"] + [y for d in c["diferenciales"] for y in d["circuitos"]]]
print("=" * 70)
print(" EXTRACCIÓN DE LOS PLANOS")
print("=" * 70)
print(f"Obras: {len(obras)} · planos leídos: {len(cuadros)} · con error: {len(errores)}")
print(f"Circuitos: {len(circuitos)} · sin rótulo: {sum(1 for x in circuitos if not x['rotulo'])}"
      f" · rótulos distintos: {len({x['rotulo'] for x in circuitos if x['rotulo']})}")
print(f"Cuadros con IGA: {(df['iga_A'] > 0).sum()} · sin circuitos: {(df['n_circuitos'] == 0).sum()}")
print("\nTipos (del título del cajetín):")
for tipo, n in df["tipo"].fillna("sin etiqueta").value_counts().items():
    print(f"  {tipo:15} {n:4}  ({n / len(df):5.1%})")
print("\nIGA (amperios):", dict(sorted(Counter(df.loc[df["iga_A"] > 0, "iga_A"]).items())))
print("\nTítulos sin etiqueta más repetidos:",
      Counter(c["titulo"] for c in cuadros if not c["tipo"]).most_common(6))
for e in errores:
    print("ERROR", e)
print(f"\nGuardado: {os.path.relpath(SALIDA_JSON, RAIZ)} y {os.path.relpath(SALIDA_CSV, RAIZ)}")
