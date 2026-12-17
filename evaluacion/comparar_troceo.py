# -*- coding: utf-8 -*-
"""
=============================================================================
 TROCEO DE LA NORMATIVA: ¿documento entero, trozos fijos o por apartados?
 ¿Y con qué modelo de embedding?
=============================================================================
 Con las 26 preguntas con respuesta de evaluacion/preguntas_rag.json:

   1. RECUPERACIÓN (sin LLM): para cada troceo y modelo, se indexa en un Qdrant
      en memoria y se buscan los 3 fragmentos más parecidos. Acierta si el
      fragmento contiene la 'evidencia' (el trozo de texto con la respuesta).
      Mido acierto@1, acierto@3, MRR y cuántos caracteres le llegan al LLM.
   2. ¿SE PUEDE DETECTAR UNA PREGUNTA SIN RESPUESTA POR EL SCORE? Comparo el
      score del primer fragmento en las preguntas con respuesta y en las 6
      trampa. Si se solapan, el umbral solo no basta y hace falta el prompt.
   3. RESPUESTA (con gemma3, T=0, semilla 42): para el mejor modelo, la
      respuesta con cada troceo. Acierta si contiene alguna de las 'claves'.

 Ejecutar:  python -m evaluacion.comparar_troceo > evaluacion/resultados/troceo.txt
=============================================================================
"""
import json
import os
import sys
import time

import numpy as np
from qdrant_client import QdrantClient, models

import config
import herramientas as h
import llm
import rag
import troceo

CARPETA = os.path.dirname(os.path.abspath(__file__))
MODELOS = ["nomic-embed-text", "bge-m3", "embeddinggemma-2"]
K = 3


def normalizar(texto):
    return " ".join(texto.lower().split())


def indexar(cliente, nombre, trozos, modelo):
    vectores = rag.embeddings([t["texto"] for t in trozos], modelo=modelo)
    cliente.create_collection(nombre, vectors_config=models.VectorParams(size=len(vectores[0]),
                                                                          distance=models.Distance.COSINE))
    cliente.upsert(nombre, points=[models.PointStruct(id=i, vector=v) for i, v in enumerate(vectores)])


def buscar(cliente, nombre, trozos, pregunta, modelo):
    q = rag.embeddings([pregunta], es_consulta=True, modelo=modelo)[0]
    puntos = cliente.query_points(nombre, query=q, limit=K).points
    return [{**trozos[p.id], "score": p.score} for p in puntos]


def responder(pregunta, fragmentos):
    return llm.chat([{"role": "system", "content": h.PROMPT_NORMATIVA},
                     {"role": "user", "content": f"FRAGMENTOS:\n{h.fragmentos_a_texto(fragmentos)}\n\n"
                                                 f"PREGUNTA: {pregunta}"}])


def main():
    with open(os.path.join(CARPETA, "preguntas_rag.json"), encoding="utf-8") as f:
        preguntas = json.load(f)["preguntas"]
    buenas = [p for p in preguntas if not p.get("trampa")]
    trampas = [p for p in preguntas if p.get("trampa")]
    documentos = troceo.leer_documentos()
    texto_total = normalizar(" ".join(d["texto"] for d in documentos))
    for p in buenas:                     # la evidencia tiene que existir tal cual
        assert normalizar(p["evidencia"]) in texto_total, p["id"]

    print("=" * 78)
    print(" TROCEO DE LA BASE DE CONOCIMIENTO")
    print("=" * 78)
    print(f"{len(documentos)} documentos · {len(buenas)} preguntas con respuesta · {len(trampas)} trampa\n")
    cliente = QdrantClient(":memory:")
    trozos_de = {e: troceo.trocear(documentos, e) for e in troceo.ESTRATEGIAS}
    for e, trozos in trozos_de.items():
        largos = [len(t["texto"]) for t in trozos]
        print(f"  {e:10} {len(trozos):3d} fragmentos, media {np.mean(largos):5.0f} caracteres, máximo {max(largos)}")

    print("\n# 1. RECUPERACIÓN (sin LLM)")
    print(f"{'modelo':18} {'troceo':10} {'acierto@1':>9} {'acierto@3':>9} {'MRR':>6} {'caract. al LLM':>15} "
          f"{'score buenas':>13} {'score trampa':>13}")
    resultados = {}
    for modelo in MODELOS:
        for estrategia, trozos in trozos_de.items():
            nombre = f"{modelo}-{estrategia}".replace(":", "_")
            indexar(cliente, nombre, trozos, modelo)
            a1 = a3 = mrr = caracteres = 0
            fallos = []
            for p in buenas:
                encontrados = buscar(cliente, nombre, trozos, p["pregunta"], modelo)
                posiciones = [i for i, f in enumerate(encontrados) if normalizar(p["evidencia"]) in normalizar(f["texto"])]
                a1 += bool(posiciones and posiciones[0] == 0)
                a3 += bool(posiciones)
                mrr += 1 / (posiciones[0] + 1) if posiciones else 0
                caracteres += sum(len(f["texto"]) for f in encontrados)
                if not posiciones:
                    fallos.append(p["id"])
                p.setdefault("score1", {})[nombre] = encontrados[0]["score"]
            s_buenas = [p["score1"][nombre] for p in buenas]
            s_trampa = [buscar(cliente, nombre, trozos, p["pregunta"], modelo)[0]["score"] for p in trampas]
            n = len(buenas)
            resultados[(modelo, estrategia)] = {"a1": a1 / n, "a3": a3 / n, "mrr": mrr / n,
                                                "caracteres": caracteres / n, "fallos": fallos,
                                                "buenas": s_buenas, "trampa": s_trampa}
            print(f"{modelo:18} {estrategia:10} {a1 / n:9.3f} {a3 / n:9.3f} {mrr / n:6.3f} {caracteres / n:15.0f} "
                  f"{np.mean(s_buenas):6.3f}±{np.std(s_buenas):.3f} {np.mean(s_trampa):6.3f}±{np.std(s_trampa):.3f}")

    print("\n  Preguntas cuya evidencia no sale entre los 3 primeros:")
    for (modelo, estrategia), r in resultados.items():
        print(f"    {modelo:18} {estrategia:10} {', '.join(r['fallos']) or 'ninguna'}")

    print("\n# 2. ¿SEPARA EL SCORE LAS PREGUNTAS SIN RESPUESTA? (troceo por secciones)")
    for modelo in MODELOS:
        r = resultados[(modelo, "secciones")]
        print(f"  {modelo:18} buenas: mín {min(r['buenas']):.3f}  media {np.mean(r['buenas']):.3f} · "
              f"trampa: máx {max(r['trampa']):.3f}  media {np.mean(r['trampa']):.3f}")
        print(f"  {'':18} trampa una a una: " + ", ".join(f"{p['id']} {s:.3f}" for p, s in zip(trampas, r["trampa"])))
        debajo = sum(1 for s in r["buenas"] if s < max(r["trampa"]))
        print(f"  {'':18} con el umbral en la trampa más alta se perderían {debajo} de {len(buenas)} preguntas buenas")

    if "--sin-llm" in sys.argv:
        return
    mejor = max(MODELOS, key=lambda m: resultados[(m, "secciones")]["mrr"])
    print(f"\n# 3. RESPUESTA DE gemma3 CON CADA TROCEO ({mejor}, T=0, semilla {config.SEMILLA})")
    print(f"{'troceo':10} {'aciertos':>9} {'trampas bien':>13} {'segundos':>9}")
    for estrategia, trozos in trozos_de.items():
        nombre = f"{mejor}-{estrategia}".replace(":", "_")
        t, bien, trampa_bien, fallos = time.time(), 0, 0, []
        for p in preguntas:
            respuesta = responder(p["pregunta"], buscar(cliente, nombre, trozos, p["pregunta"], mejor))
            if p.get("trampa"):
                ok = h.NO_LO_SE.lower().rstrip(".") in respuesta.lower()
                trampa_bien += ok
            else:
                ok = any(c.lower() in respuesta.lower() for c in p["claves"])
                bien += ok
            if not ok:
                fallos.append(f"{p['id']}: {respuesta[:110]!r}")
        print(f"{estrategia:10} {bien:4d}/{len(buenas)} {trampa_bien:8d}/{len(trampas)} {time.time() - t:9.0f}")
        for fallo in fallos:
            print(f"     fallo {fallo}")


if __name__ == "__main__":
    main()
