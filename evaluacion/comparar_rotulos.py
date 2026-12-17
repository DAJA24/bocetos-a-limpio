# -*- coding: utf-8 -*-
"""
=============================================================================
 RÓTULOS: ¿qué modelo de embedding y a partir de qué score me fío?
=============================================================================
 Lo mismo que el comparar_embeddings.py de la tarea anterior, pero contra el
 archivo REAL (los 1.139 rótulos distintos de los 438 cuadros de los planos):

   1. evaluacion/rotulos_prueba.json: 47 rótulos como salen al leer un boceto y
      qué rótulos del archivo valen como respuesta (en el archivo real hay
      varias formas de escribir lo mismo: "Alumbrado Cabina", "Alumb. Cabina").
      7 de ellos no están en el archivo de ese tipo: ahí hay que preguntar.
   2. Para cada modelo, embeddings de los rótulos del archivo y de los leídos y
      búsqueda EXACTA por coseno con numpy, filtrando por tipo (como Qdrant).
   3. Acierto@1 y MRR, y con cada umbral y margen: cuántos se cambian bien,
      cuántos se cambian MAL (lo peor: nadie lo revisa) y cuántos se preguntan.
      La regla es la misma del agente (agente.elegir_rotulo).
   4. Elección por COSTE: preguntar le cuesta al técnico unos segundos; un
      rótulo cambiado mal puede acabar en el plano. Cuento 1 por pregunta y 5
      por cambio malo, y me quedo con el umbral y margen de menor coste.

 Ejecutar (con el archivo cargado: python seed.py):
     python -m evaluacion.comparar_rotulos > evaluacion/resultados/rotulos.txt
=============================================================================
"""
import json
import os
import time

import numpy as np

import db
import rag
from agente import clave, elegir_rotulo

CARPETA = os.path.dirname(os.path.abspath(__file__))
MODELOS = ["nomic-embed-text", "bge-m3", "paraphrase-multilingual", "embeddinggemma-2"]
UMBRALES = [0.60, 0.65, 0.70, 0.75, 0.80, 0.85, 0.90]
MARGENES = [0.0, 0.02, 0.05]
COSTE_PREGUNTA, COSTE_MAL = 1, 5


def acierta(rotulo, valen):
    return clave(rotulo) in {clave(v) for v in valen}


def candidatos_por_modelo(modelo, casos, archivo):
    vectores = np.array(rag.embeddings([r["rotulo"] for r in archivo], modelo=modelo))
    vectores /= np.linalg.norm(vectores, axis=1, keepdims=True)
    consultas = np.array(rag.embeddings([c["leido"] for c in casos], es_consulta=True, modelo=modelo))
    consultas /= np.linalg.norm(consultas, axis=1, keepdims=True)
    tipos = np.array([r["tipo"] for r in archivo])
    resultado = []
    for caso, q in zip(casos, consultas):
        idx = np.where(tipos == caso["tipo"])[0]                 # filtro por tipo
        scores = vectores[idx] @ q                                # coseno (ya normalizados)
        orden = idx[np.argsort(-scores)][:5]
        resultado.append([{"rotulo": archivo[i]["rotulo"], "veces": archivo[i]["veces"],
                           "score": float(vectores[i] @ q)} for i in orden])
    return resultado


def main():
    with open(os.path.join(CARPETA, "rotulos_prueba.json"), encoding="utf-8") as f:
        casos = json.load(f)["casos"]
    archivo = db.listar_rotulos()
    con_respuesta = [i for i, c in enumerate(casos) if c["valen"]]
    print("=" * 78)
    print(" RÓTULOS LEÍDOS -> RÓTULOS DEL ARCHIVO REAL")
    print("=" * 78)
    print(f"Archivo: {len(archivo)} rótulos distintos. Prueba: {len(casos)} leídos "
          f"({len(con_respuesta)} con respuesta, {len(casos) - len(con_respuesta)} que no están)\n")

    # Comprobación: los rótulos que "valen" existen de verdad en el archivo de ese tipo
    existentes = {(r["tipo"], clave(r["rotulo"])) for r in archivo}
    for c in casos:
        for v in c["valen"]:
            if (c["tipo"], clave(v)) not in existentes:
                print(f"  ojo: «{v}» no está en el archivo de {c['tipo']}")

    # 1. Comparación de modelos
    print("# 1. MODELOS (búsqueda exacta por coseno, filtrada por tipo)")
    print(f"{'modelo':26} {'acierto@1':>10} {'acierto@3':>10} {'MRR':>7} {'segundos':>9}")
    todos = {}
    for modelo in MODELOS:
        t = time.time()
        cand = candidatos_por_modelo(modelo, casos, archivo)
        segundos = time.time() - t
        todos[modelo] = cand
        a1 = np.mean([acierta(cand[i][0]["rotulo"], casos[i]["valen"]) for i in con_respuesta])
        a3 = np.mean([any(acierta(x["rotulo"], casos[i]["valen"]) for x in cand[i][:3]) for i in con_respuesta])
        mrr = np.mean([next((1 / (k + 1) for k, x in enumerate(cand[i]) if acierta(x["rotulo"], casos[i]["valen"])), 0)
                       for i in con_respuesta])
        print(f"{modelo:26} {a1:10.3f} {a3:10.3f} {mrr:7.3f} {segundos:9.1f}")

    # 2. Umbral y margen con cada modelo
    print("\n# 2. UMBRAL Y MARGEN (misma regla que el agente)")
    print("   bien = cambiado a un rótulo que vale · MAL = cambiado a uno que no vale (o cambiado")
    print("   cuando no está en el archivo) · preg = se le pregunta a la persona")
    resumen = {}
    for modelo in MODELOS:
        print(f"\n  {modelo}")
        print(f"  {'umbral':>7} {'margen':>7} {'bien':>5} {'MAL':>5} {'preg':>5}")
        for umbral in UMBRALES:
            for margen in MARGENES:
                bien = mal = preg = 0
                for caso, cand in zip(casos, todos[modelo]):
                    limpio, _ = elegir_rotulo(caso["leido"], cand, umbral, margen)
                    if limpio is None:
                        preg += 1
                    elif caso["valen"] and acierta(limpio, caso["valen"]):
                        bien += 1
                    else:
                        mal += 1
                resumen[(modelo, umbral, margen)] = (bien, mal, preg)
                print(f"  {umbral:7.2f} {margen:7.2f} {bien:5d} {mal:5d} {preg:5d}")

    # 3. Elección por coste
    print(f"\n# 3. ELECCIÓN: coste = {COSTE_PREGUNTA} x preguntados + {COSTE_MAL} x cambiados mal")
    elegidos = {}
    for modelo in MODELOS:
        sin_mal = [v for k, v in resumen.items() if k[0] == modelo and v[1] == 0]
        (_, umbral, margen), (bien, mal, preg) = min(
            ((k, v) for k, v in resumen.items() if k[0] == modelo),
            key=lambda kv: (COSTE_PREGUNTA * kv[1][2] + COSTE_MAL * kv[1][1], -kv[0][1]))
        elegidos[modelo] = (umbral, margen)
        print(f"  {modelo:26} umbral {umbral:.2f} margen {margen:.2f} -> {bien} bien, {mal} mal, {preg} "
              f"preguntados (coste {COSTE_PREGUNTA * preg + COSTE_MAL * mal})"
              + ("" if sin_mal else " · ningún umbral llega a 0 cambios malos"))

    # 4. Los cambios malos del punto elegido: ¿qué falla?
    print("\n# 4. CAMBIOS MALOS en el punto elegido de cada modelo")
    for modelo in MODELOS:
        umbral, margen = elegidos[modelo]
        for caso, cand in zip(casos, todos[modelo]):
            limpio, _ = elegir_rotulo(caso["leido"], cand, umbral, margen)
            if limpio and not (caso["valen"] and acierta(limpio, caso["valen"])):
                print(f"  {modelo:26} {caso['tipo']:9} «{caso['leido']}» -> «{limpio}» "
                      f"(vale: {', '.join(caso['valen']) or 'ninguno, no está en el archivo'})")

    # 5. Detalle de cada modelo, para ver los fallos
    mejor = max(MODELOS, key=lambda m: resumen[(m, *elegidos[m])][0] - resumen[(m, *elegidos[m])][1])
    print(f"\n# 5. DETALLE con {mejor} (los 3 primeros candidatos)")
    for caso, cand in zip(casos, todos[mejor]):
        marca = "ok " if caso["valen"] and acierta(cand[0]["rotulo"], caso["valen"]) else ("-- " if not caso["valen"] else "XX ")
        tops = " | ".join(f"{x['rotulo']} {x['score']:.3f}" for x in cand[:3])
        print(f"  {marca}{caso['tipo']:13} {caso['leido']:28} -> {tops}")


if __name__ == "__main__":
    main()
