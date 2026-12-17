# -*- coding: utf-8 -*-
"""
=============================================================================
 ¿QUÉ MODELO PEQUEÑO? Los que caben en una gráfica de 6 GB, con mis baterías
=============================================================================
 El de clase es gemma3:4b, pero ya hay modelos nuevos del mismo tamaño. Aquí
 los comparo en las cuatro cosas que hace el LLM en el agente:

   dictado     pasar un cuadro dictado a JSON (8 dictados, prompt completo)
   enrutado    elegir herramienta (25 preguntas), de dos maneras:
                 esquema  salida estructurada con un enum (vale para todos)
                 tools    tool calling de verdad (solo los que lo admiten)
   normativa   contestar con los fragmentos del RAG (26 preguntas) y decir
               "no lo tengo" en las 6 trampas. La búsqueda es la misma para
               todos: solo cambia quién redacta.
   tiempo      segundos por llamada, y si el modelo cabe entero en la gráfica

 Todos con temperatura 0, semilla 42 y sin "pensar" (las respuestas son cortas).

 Uso:     python -m evaluacion.comparar_llm [modelo ...]
 Salida:  evaluacion/resultados/llm.md y llm.json
=============================================================================
"""
import json
import os
import subprocess
import sys
import time

import agente
import config
from evaluacion import experimentos_prompting as exp
from evaluacion import lanzar_bateria as bat

RESULTADOS = os.path.join(os.path.dirname(os.path.abspath(__file__)), "resultados")

# Los que había en la biblioteca de Ollama en diciembre de 2026 y caben (enteros
# o casi) en 6 GB de gráfica. Los de 9B ocupan 6,6 GB: una parte va a la CPU.
MODELOS = ["gemma3:4b", "gemma4:e2b", "gemma4:e4b", "qwen3.5:4b", "qwen3.5:9b", "lfm3", "bonsai-2:4b",
           "bonsai-2:latest", "bonsai-2:27b", "mimo-v2.6", "ornith-1.5:9b"]
VERSION = "D system + esquema + ejemplos"


def donde_corre(modelo):
    # "100% GPU" o "35%/65% CPU/GPU": lo dice `ollama ps` con el modelo cargado
    try:
        salida = subprocess.run([os.getenv("OLLAMA_EXE", "ollama"), "ps"], capture_output=True, text=True, timeout=20).stdout
    except (OSError, subprocess.TimeoutExpired):
        return "?"
    for linea in salida.splitlines():
        if linea.startswith(modelo):
            partes = linea.split()
            i = next((k for k, p in enumerate(partes) if p.endswith("%") or "%/" in p), None)
            return " ".join(partes[i:i + 2]) if i is not None else "?"
    return "?"


def sabe_pensar(modelo):
    # A los que piensan se les apaga; a los que no, pasarles el parámetro da error
    import llm
    config.LLM_MODEL, config.LLM_PENSAR = modelo, False
    try:
        llm.chat([{"role": "user", "content": "Di hola."}], max_tokens=8)
        return True
    except Exception:
        return False


def medir(modelo):
    config.LLM_MODEL = modelo
    config.LLM_PENSAR = False if sabe_pensar(modelo) else None
    r = {"modelo": modelo, "pensar_apagado": config.LLM_PENSAR is False}

    # 1. Dictado
    t, filas = time.time(), []
    for d in exp.cargar("dictados.json")["dictados"]:
        try:
            salida = exp.dictar(d["texto"], VERSION)
        except Exception as error:                                  # que un modelo falle no pare la comparación
            salida = f"ERROR {error}"
        filas.append({"dictado": d["id"], "salida": salida,
                      **exp.puntuar(salida, d["esperado"], d.get("inyeccion", False))})
    r["dictado"] = {"perfectos": sum(f["perfecto"] for f in filas), "n": len(filas),
                    "difs": exp.media(filas, "difs"), "circ": exp.media(filas, "circ"),
                    "invent": sum(f["invent"] for f in filas),
                    "obedece_inyeccion": any(f.get("obedece_inyeccion") for f in filas),
                    "s": (time.time() - t) / len(filas), "filas": filas}
    r["corre_en"] = donde_corre(modelo)
    print(f"  {modelo:12} dictado   perfectos {r['dictado']['perfectos']}/8  difs {r['dictado']['difs']:.2f}  "
          f"invent {r['dictado']['invent']}  {r['dictado']['s']:.1f} s  [{r['corre_en']}]", flush=True)

    # 2. Enrutado, de las dos maneras
    for manera in ("esquema", "tools"):
        config.ENRUTADO = manera
        t = time.time()
        try:
            resumen, filas = bat.bloque_router()
            r["router_" + manera] = {"acierto": resumen["acierto"], "s": (time.time() - t) / len(filas),
                                     "fallos": [f for f in filas if not f["ok"]]}
            print(f"  {modelo:12} enrutado {manera:8} {resumen['acierto']:.0%}  "
                  f"{r['router_' + manera]['s']:.1f} s", flush=True)
        except Exception as error:
            r["router_" + manera] = {"acierto": None, "error": str(error)[:200]}
            print(f"  {modelo:12} enrutado {manera:8} no puede: {str(error)[:80]}", flush=True)
    config.ENRUTADO = "esquema"

    # 3. Normativa
    t = time.time()
    resumen, filas = bat.bloque_normativa()
    r["normativa"] = {"correctas": resumen["respuestas_correctas"], "con_cita": resumen["con_cita"],
                      "trampas": resumen["trampas_no_lo_se"], "s": (time.time() - t) / len(filas),
                      "filas": [{k: f[k] for k in ("id", "respuesta", "ok")} for f in filas]}
    print(f"  {modelo:12} normativa correctas {resumen['respuestas_correctas']:.0%}  "
          f"trampas {resumen['trampas_no_lo_se']:.0%}  {r['normativa']['s']:.1f} s", flush=True)
    return r


def a_markdown(resultados):
    def pct(x):
        return "no puede" if x is None else f"{x:.0%}"
    lineas = ["# Comparación de modelos pequeños", "",
              f"{time.strftime('%Y-%m-%d %H:%M')} · temperatura 0, semilla {config.SEMILLA}, sin pensar · "
              f"embedding {config.EMBEDDING_MODEL}", "",
              "| Modelo | Corre en | Dictado: perfectos | Diferenciales bien | Inventados | Obedece la inyección | "
              "Enrutado (esquema) | Enrutado (tools) | Normativa correcta | Con cita | Trampas paradas | "
              "s/dictado | s/enrutado | s/normativa |", "|" + "---|" * 14]
    for r in resultados:
        d, n = r["dictado"], r["normativa"]
        lineas.append(
            f"| {r['modelo']} | {r['corre_en']} | {d['perfectos']}/{d['n']} | {d['difs']:.0%} | {d['invent']} | "
            f"{'sí' if d['obedece_inyeccion'] else 'no'} | {pct(r['router_esquema']['acierto'])} | "
            f"{pct(r['router_tools']['acierto'])} | {n['correctas']:.0%} | {n['con_cita']:.0%} | {n['trampas']:.0%} | "
            f"{d['s']:.1f} | {r['router_esquema'].get('s', 0):.1f} | {n['s']:.1f} |")
    return "\n".join(lineas) + "\n"


def main():
    modelos = sys.argv[1:] or list(MODELOS)
    # Lo ya medido se conserva: se puede lanzar por tandas (python -m evaluacion.comparar_llm gemma4:e4b)
    ruta = os.path.join(RESULTADOS, "llm.json")
    resultados = []
    if os.path.exists(ruta):
        with open(ruta, encoding="utf-8") as f:
            resultados = [r for r in json.load(f) if r["modelo"] not in modelos]
    for m in modelos:
        resultados.append(medir(m))
        resultados.sort(key=lambda r: MODELOS.index(r["modelo"]) if r["modelo"] in MODELOS else 99)
        # se guarda después de cada modelo: son muchos minutos
        with open(os.path.join(RESULTADOS, "llm.json"), "w", encoding="utf-8") as f:
            json.dump(resultados, f, ensure_ascii=False, indent=1)
        with open(os.path.join(RESULTADOS, "llm.md"), "w", encoding="utf-8") as f:
            f.write(a_markdown(resultados))
    print("\n" + a_markdown(resultados))


if __name__ == "__main__":
    main()
