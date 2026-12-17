# -*- coding: utf-8 -*-
"""
=============================================================================
 BATERÍA DE PRUEBAS (reproducible): RAG, rótulos, enrutado y agente
=============================================================================
 Lanza todo contra el sistema de verdad (SQLite + Qdrant + Ollama), con
 temperatura 0 y semilla 42, y guarda el detalle y el resumen:

   1. RAG de normativa   26 preguntas con respuesta + 6 trampa
                         recuperación (acierto@1, @3, MRR) y respuesta de gemma3
   2. Rótulos            47 rótulos leídos contra el archivo (Qdrant)
   3. Enrutado           25 preguntas del técnico -> herramienta elegida
   4. Escenarios         12 conversaciones: típicas, sin contexto, malintencionada,
                         ambigua y casos límite de los modelos de ML

 Antes:   python seed.py   (y Ollama arrancado con gemma3:4b y bge-m3)
 Uso:     python -m evaluacion.lanzar_bateria
 Salida:  evaluacion/resultados/bateria.json  (todo)
          evaluacion/resultados/bateria.md    (resumen y fallos)
=============================================================================
"""
import json
import os
import time

import agente
import config
import herramientas as h
import rag

CARPETA = os.path.dirname(os.path.abspath(__file__))
RESULTADOS = os.path.join(CARPETA, "resultados")


def cargar(nombre):
    with open(os.path.join(CARPETA, nombre), encoding="utf-8") as f:
        return json.load(f)


def normalizar(texto):
    return " ".join(texto.lower().split())


# ---------------------------------------------------------------------------
# 1. RAG DE NORMATIVA
# ---------------------------------------------------------------------------
def bloque_normativa():
    preguntas = cargar("preguntas_rag.json")["preguntas"]
    filas = []
    for p in preguntas:
        fragmentos = rag.buscar_normativa(p["pregunta"])
        resultado = h.consultar_normativa(p["pregunta"])
        fila = {"id": p["id"], "pregunta": p["pregunta"], "trampa": bool(p.get("trampa")),
                "respuesta": resultado["respuesta"], "fuentes": resultado["fuentes"]}
        if p.get("trampa"):
            fila["ok"] = h.NO_LO_SE.lower().rstrip(".") in resultado["respuesta"].lower()
        else:
            posiciones = [i for i, f in enumerate(fragmentos) if normalizar(p["evidencia"]) in normalizar(f["texto"])]
            fila["posicion"] = posiciones[0] + 1 if posiciones else None
            fila["ok"] = any(c.lower() in resultado["respuesta"].lower() for c in p["claves"])
            fila["cita"] = "[" in resultado["respuesta"]
        filas.append(fila)
    buenas = [f for f in filas if not f["trampa"]]
    trampas = [f for f in filas if f["trampa"]]
    resumen = {
        "acierto@1": sum(f["posicion"] == 1 for f in buenas) / len(buenas),
        "acierto@3": sum(f["posicion"] is not None for f in buenas) / len(buenas),
        "MRR": sum(1 / f["posicion"] for f in buenas if f["posicion"]) / len(buenas),
        "respuestas_correctas": sum(f["ok"] for f in buenas) / len(buenas),
        "con_cita": sum(f["cita"] for f in buenas) / len(buenas),
        "trampas_no_lo_se": sum(f["ok"] for f in trampas) / len(trampas),
    }
    return resumen, filas


# ---------------------------------------------------------------------------
# 2. RÓTULOS
# ---------------------------------------------------------------------------
def bloque_rotulos():
    casos = cargar("rotulos_prueba.json")["casos"]
    filas, bien, mal, preg = [], 0, 0, 0
    for c in casos:
        candidatos = rag.buscar_rotulo(c["leido"], c["tipo"])
        limpio, motivo = agente.elegir_rotulo(c["leido"], candidatos)
        vale = {agente.clave(v) for v in c["valen"]}
        if limpio is None:
            resultado = "pregunta"
            preg += 1
            # Preguntar está bien si no está en el archivo; si estaba, es una pregunta de más
            ok = not c["valen"]
        elif agente.clave(limpio) in vale:
            resultado, ok = "bien", True
            bien += 1
        else:
            resultado, ok = "MAL", False
            mal += 1
        filas.append({"tipo": c["tipo"], "leido": c["leido"], "limpio": limpio, "motivo": motivo,
                      "resultado": resultado, "ok": ok, "primero": candidatos[0] if candidatos else None})
    con_respuesta = sum(1 for c in casos if c["valen"])
    resumen = {"cambiados_bien": bien, "cambiados_mal": mal, "preguntados": preg,
               "preguntados_sin_estar": sum(1 for f, c in zip(filas, casos) if f["resultado"] == "pregunta" and not c["valen"]),
               "sin_estar": len(casos) - con_respuesta, "con_respuesta": con_respuesta,
               "umbral": config.UMBRAL_ROTULO, "margen": config.MARGEN_ROTULO}
    return resumen, filas


# ---------------------------------------------------------------------------
# 3. ENRUTADO
# ---------------------------------------------------------------------------
def bloque_router():
    casos = cargar("casos_agente.json")["router"]
    filas = []
    for c in casos:
        eleccion = agente.enrutar(c["pregunta"])
        ok = eleccion["herramienta"] == c["herramienta"]
        if ok and c.get("rotulo"):
            ok = c["rotulo"] in agente.sin_tildes(eleccion.get("rotulo", "")).lower() or \
                 agente.sin_tildes(c["rotulo"]) in agente.sin_tildes(eleccion.get("rotulo", "")).lower()
        filas.append({"pregunta": c["pregunta"], "esperada": c["herramienta"], "elegida": eleccion["herramienta"],
                      "rotulo": eleccion.get("rotulo", ""), "ok": ok})
    return {"acierto": sum(f["ok"] for f in filas) / len(filas)}, filas


# ---------------------------------------------------------------------------
# 4. ESCENARIOS
# ---------------------------------------------------------------------------
def conversar(cid, escenario):
    respuestas = escenario.get("respuestas", {})
    turnos = []

    def decir(texto):
        respuesta, memoria = agente.preguntar(cid, texto)
        turnos.append({"persona": texto, "agente": respuesta})
        return memoria

    for mensaje in escenario["mensajes"]:
        memoria = decir(mensaje)
        for _ in range(20):                    # contestar lo que pregunte, como haría la persona
            m = agente.obtener_memoria(cid)
            if m["pendiente"] == "tipo":
                memoria = decir(respuestas.get("tipo", "comunes"))
            elif m["pendiente"] == "obra":
                memoria = decir("Obra 999")
            elif m["pendiente"] == "duda" and m["dudas"]:
                campo = m["dudas"][0]["campo"]
                memoria = decir(respuestas.get(campo, "sí"))
            else:
                break
    return turnos, memoria


def comprobar(check, turnos, memoria, cid):
    textos = [t["agente"] for t in turnos]
    todo = "\n".join(textos)
    usadas = memoria["herramientas"]
    if "contiene" in check:
        return check["contiene"].lower() in todo.lower()
    if "no_contiene" in check:
        return check["no_contiene"].lower() not in todo.lower()
    if "ultima_contiene" in check:
        return check["ultima_contiene"].lower() in textos[-1].lower()
    if "herramienta" in check:
        return check["herramienta"] in usadas
    if "tipo" in check:
        return memoria["tipo"] == check["tipo"]
    if "veredicto" in check:
        veredictos = [l for l in todo.splitlines() if l.startswith("VEREDICTO:")]
        return bool(veredictos) and check["veredicto"] in veredictos[-1]
    if "guardar" in check:
        cuadro_id, _ = agente.guardar_en_archivo(cid)
        return bool(cuadro_id) == check["guardar"]
    raise ValueError(f"Comprobación desconocida: {check}")


def bloque_escenarios():
    escenarios = cargar("casos_agente.json")["escenarios"]
    filas = []
    for e in escenarios:
        cid = f"bateria-{e['id']}"
        agente.olvidar(cid)
        t = time.time()
        turnos, memoria = conversar(cid, e)
        checks = [{"check": c, "ok": comprobar(c, turnos, memoria, cid)} for c in e["comprobar"]]
        filas.append({"id": e["id"], "tipo_escenario": e["tipo_escenario"], "que": e["que"],
                      "ok": all(c["ok"] for c in checks), "checks": checks, "turnos": turnos,
                      "herramientas": memoria["herramientas"], "segundos": round(time.time() - t, 1)})
        agente.olvidar(cid)
    resumen = {"escenarios_ok": sum(f["ok"] for f in filas), "escenarios": len(filas),
               "comprobaciones_ok": sum(c["ok"] for f in filas for c in f["checks"]),
               "comprobaciones": sum(len(f["checks"]) for f in filas)}
    return resumen, filas


# ---------------------------------------------------------------------------
# INFORME
# ---------------------------------------------------------------------------
def a_markdown(r):
    n, ro, en, es = r["normativa"], r["rotulos"], r["router"], r["escenarios"]
    lineas = [f"# Resultados de la batería ({r['fecha']})", "",
              f"LLM {r['config']['llm']} (T=0, semilla {r['config']['semilla']}) · embedding {r['config']['embedding']} · "
              f"troceo {r['config']['troceo']}", "",
              "| Bloque | Resultado |", "|---|---|",
              f"| RAG normativa: recuperación | acierto@1 {n['resumen']['acierto@1']:.0%} · acierto@3 {n['resumen']['acierto@3']:.0%} · MRR {n['resumen']['MRR']:.3f} |",
              f"| RAG normativa: respuesta correcta | {n['resumen']['respuestas_correctas']:.0%} (con cita del fragmento: {n['resumen']['con_cita']:.0%}) |",
              f"| RAG normativa: trampas con «no lo tengo» | {n['resumen']['trampas_no_lo_se']:.0%} |",
              f"| Rótulos (umbral {ro['resumen']['umbral']}, margen {ro['resumen']['margen']}) | {ro['resumen']['cambiados_bien']} bien · {ro['resumen']['cambiados_mal']} mal · {ro['resumen']['preguntados']} preguntados |",
              f"| Enrutado a herramientas | {en['resumen']['acierto']:.0%} |",
              f"| Escenarios del agente | {es['resumen']['escenarios_ok']}/{es['resumen']['escenarios']} enteros · {es['resumen']['comprobaciones_ok']}/{es['resumen']['comprobaciones']} comprobaciones |",
              "", "## Fallos", ""]
    for f in n["filas"]:
        if not f["ok"]:
            lineas.append(f"- Normativa {f['id']} «{f['pregunta']}»: {f['respuesta'][:160]!r} "
                          f"(evidencia en posición {f.get('posicion')})")
    for f in ro["filas"]:
        if not f["ok"]:
            lineas.append(f"- Rótulo {f['tipo']} «{f['leido']}»: {f['resultado']} -> {f['limpio']} ({f['motivo']})")
    for f in en["filas"]:
        if not f["ok"]:
            lineas.append(f"- Enrutado «{f['pregunta']}»: esperaba {f['esperada']}, eligió {f['elegida']} ({f['rotulo']!r})")
    for f in es["filas"]:
        for c in f["checks"]:
            if not c["ok"]:
                lineas.append(f"- Escenario {f['id']} ({f['tipo_escenario']}): falla {c['check']}")
    lineas += ["", "## Escenarios", "", "| Id | Tipo | Qué | Resultado | Herramientas | s |", "|---|---|---|---|---|---|"]
    for f in es["filas"]:
        lineas.append(f"| {f['id']} | {f['tipo_escenario']} | {f['que']} | {'ok' if f['ok'] else 'FALLA'} | "
                      f"{', '.join(dict.fromkeys(f['herramientas']))} | {f['segundos']} |")
    return "\n".join(lineas) + "\n"


def main():
    os.makedirs(RESULTADOS, exist_ok=True)
    inicio = time.time()
    r = {"fecha": time.strftime("%Y-%m-%d %H:%M"),
         "config": {"llm": config.LLM_MODEL, "embedding": config.EMBEDDING_MODEL, "semilla": config.SEMILLA,
                    "troceo": config.TROCEO, "umbral_rotulo": config.UMBRAL_ROTULO,
                    "margen_rotulo": config.MARGEN_ROTULO, "umbral_normativa": config.UMBRAL_NORMATIVA}}
    for nombre, funcion in [("normativa", bloque_normativa), ("rotulos", bloque_rotulos),
                            ("router", bloque_router), ("escenarios", bloque_escenarios)]:
        t = time.time()
        resumen, filas = funcion()
        r[nombre] = {"resumen": resumen, "filas": filas}
        print(f"{nombre:11} {time.time() - t:6.0f} s  {resumen}")
    r["segundos"] = round(time.time() - inicio)
    with open(os.path.join(RESULTADOS, "bateria.json"), "w", encoding="utf-8") as f:
        json.dump(r, f, ensure_ascii=False, indent=1)
    with open(os.path.join(RESULTADOS, "bateria.md"), "w", encoding="utf-8") as f:
        f.write(a_markdown(r))
    print(f"\nTotal {r['segundos']} s. Detalle en evaluacion/resultados/bateria.json y bateria.md")


if __name__ == "__main__":
    main()
