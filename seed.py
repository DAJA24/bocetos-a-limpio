# -*- coding: utf-8 -*-
"""
=============================================================================
 CARGAR EL ARCHIVO Y LA BASE DE CONOCIMIENTO (desde cero)
=============================================================================
   1. SQLite: los cuadros del archivo (datos/planos.json, sacados de los planos
      reales en PDF) que tienen tipo y circuitos, en una transacción.
   2. SQLite: la tabla de rótulos distintos por tipo, con las veces que salen.
   3. SQLite: la base de conocimiento troceada por apartados (troceo.py).
   4. Qdrant: las tres colecciones (cuadros, rotulos, normativa) con el mismo ID.

 Ejecutar (Ollama arrancado, con nomic-embed-text):
     python seed.py
=============================================================================
"""
import json
import sys
import time

import config
import db
import rag
import troceo


def cuadros_del_archivo() -> list[dict]:
    with open(config.PLANOS_JSON, encoding="utf-8") as f:
        planos = json.load(f)
    # Los planos sin tipo (títulos como "ESQUEMA UNIFILAR") no entran en el
    # archivo: el agente filtra por tipo y no sabría dónde ponerlos.
    return [p for p in planos if p["tipo"] and (p["diferenciales"] or p["sin_diferencial"])]


def main():
    inicio = time.time()
    if "--solo-indice" in sys.argv:
        # Rehace Qdrant con lo que hay en SQLite, sin borrar los cuadros que ha
        # guardado el agente (seed.py a secas vuelve a empezar desde planos.json)
        fragmentos = db.listar_fragmentos()
    else:
        cuadros = cuadros_del_archivo()
        db.crear_esquema(reiniciar=True)
        db.cargar_archivo(cuadros)
        db.recontar_rotulos()
        fragmentos = db.guardar_fragmentos(troceo.trocear(troceo.leer_documentos(), config.TROCEO))
    print(f"SQLite: {db.contar()}  ({time.time() - inicio:.1f} s)")

    inicio = time.time()
    rag.borrar_indice_local()
    rag.crear_colecciones(reiniciar=True)
    rag.indexar_cuadros(db.todos_los_cuadros())
    rag.indexar_rotulos(db.listar_rotulos())
    rag.indexar_fragmentos(fragmentos)
    print(f"Qdrant: {rag.contar()}  ({time.time() - inicio:.1f} s, embedding {config.EMBEDDING_MODEL}, "
          f"troceo '{config.TROCEO}')")


if __name__ == "__main__":
    main()
