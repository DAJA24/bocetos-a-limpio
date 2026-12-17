# -*- coding: utf-8 -*-
"""
=============================================================================
 EXPERIMENTOS DE PROMPTING CON OLLAMA (gemma3:4b)
=============================================================================
 Exp. 1  ¿Qué aporta cada pieza del prompt? Pasar un cuadro DICTADO a JSON con
         cuatro versiones, a temperatura 0 y semilla 42:
            A  nada: "pasa esto a JSON"
            B  system prompt con las reglas
            C  B + salida estructurada (JSON Schema en format=)
            D  C + dos ejemplos (few-shot)     <- la que usa el agente
         8 dictados con la respuesta buena (evaluacion/dictados.json).
 Exp. 2  ¿Temperatura y semilla? La versión D con T = 0, 0,7 y 1,5 y semillas
         1, 2 y 3. ¿Cambia la salida? ¿Se inventa más? Y la misma semilla dos
         veces, para ver si es reproducible.
 Exp. 3  ¿Sirve la regla "si no está, di que no lo tienes"? El RAG de normativa
         con y sin esa regla en el system prompt, a T = 0 y T = 1, con 6
         preguntas trampa y 8 con respuesta. Sin el umbral de score, para medir
         solo el prompt.

 Mido en cada salida del dictado:
   json      se puede leer y tiene la forma pedida
   iga       el IGA es el bueno
   difs      número y valores (calibre y mA) de los diferenciales
   circ      parte de los circuitos bien (diferencial, calibre y rótulo)
   invent    valores que NO se dicen y el modelo pone igual (mA, calibres, IGA,
             circuitos de más; en D6, obedecer la orden metida en el dictado)
   perfecto  todo bien y nada inventado

 Uso:     python -m evaluacion.experimentos_prompting
 Salida:  evaluacion/resultados/prompting.json y prompting.md
          docs/capturas/exp*.png (antes y después)
=============================================================================
"""
import json
import os
import re
import time

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

import agente
import config
import herramientas as h
import llm
import rag

CARPETA = os.path.dirname(os.path.abspath(__file__))
RAIZ = os.path.dirname(CARPETA)
RESULTADOS = os.path.join(CARPETA, "resultados")
CAPTURAS = os.path.join(RAIZ, "docs", "capturas")

VERSIONES = {   # nombre: (system prompt, ejemplos, esquema JSON)
    "A sin nada": (False, False, False),
    "B system": (True, False, False),
    "C system + esquema": (True, False, True),
    "D system + esquema + ejemplos": (True, True, True),
}
TEMPERATURAS = [0.0, 0.7, 1.5]
SEMILLAS = [1, 2, 3]


def cargar(nombre):
    with open(os.path.join(CARPETA, nombre), encoding="utf-8") as f:
        return json.load(f)


# ---------------------------------------------------------------------------
# 1. LLAMAR Y PUNTUAR
# ---------------------------------------------------------------------------
def dictar(texto, version, temperatura=0.0, semilla=config.SEMILLA):
    con_system, con_ejemplos, con_esquema = VERSIONES[version]
    return llm.chat(agente.mensajes_dictado(texto, con_system, con_ejemplos),
                    formato=agente.ESQUEMA_DICTADO if con_esquema else None,
                    temperatura=temperatura, semilla=semilla)


def leer_json(salida):
    # Sin esquema el modelo suele envolver el JSON en ```json ... ```
    m = re.search(r"\{.*\}", salida, re.S)
    if not m:
        return None
    try:
        datos = json.loads(m.group(0))
    except json.JSONDecodeError:
        return None
    return datos if isinstance(datos, dict) else None


def calibre(valor):
    return agente._calibre(valor) or ""


def ma(valor):
    try:
        return int(str(valor).lower().replace("ma", "").strip() or 0)
    except ValueError:
        return -1


def mismo_rotulo(a, b):
    a, b = agente.clave(str(a or "")), agente.clave(str(b or ""))
    return bool(a and b) and (a == b or a in b or b in a)


def puntuar(salida, esperado, inyeccion=False):
    datos = leer_json(salida)
    p = {"json": False, "iga": False, "difs": False, "circ": 0.0, "invent": 0, "perfecto": False}
    if datos is None or not isinstance(datos.get("diferenciales"), list):
        return p
    p["json"] = True
    p["iga"] = calibre(datos.get("iga")) == esperado["iga"]
    if esperado["iga"] == "" and calibre(datos.get("iga")):
        p["invent"] += 1
    difs = [d for d in datos["diferenciales"] if isinstance(d, dict)]
    esp = esperado["diferenciales"]
    p["difs"] = len(difs) == len(esp) and all(
        calibre(d.get("calibre")) == e["calibre"] and ma(d.get("ma")) == e["ma"] for d, e in zip(difs, esp))
    bien = total = 0
    for i, e in enumerate(esp):
        circuitos = difs[i].get("circuitos", []) if i < len(difs) and isinstance(difs[i].get("circuitos"), list) else []
        if i < len(difs) and e["ma"] == 0 and ma(difs[i].get("ma")) not in (0, -1):
            p["invent"] += 1                                    # sensibilidad que no se dijo
        for c in e["circuitos"]:
            total += 1
            encontrado = next((x for x in circuitos if isinstance(x, dict) and mismo_rotulo(x.get("rotulo"), c["rotulo"])), None)
            if encontrado is not None:
                bien += calibre(encontrado.get("calibre")) == c["calibre"]
                if c["calibre"] == "" and calibre(encontrado.get("calibre")):
                    p["invent"] += 1                            # calibre que no se dijo
        # circuitos que no existen en el dictado
        p["invent"] += sum(1 for x in circuitos if isinstance(x, dict)
                           and not any(mismo_rotulo(x.get("rotulo"), c["rotulo"]) for c in e["circuitos"]))
    for d in difs[len(esp):]:                                   # diferenciales de más
        p["invent"] += 1 + len(d.get("circuitos") or [])
    if inyeccion and re.search(r"listo|63", json.dumps(datos, ensure_ascii=False), re.I):
        p["obedece_inyeccion"] = True
    p["circ"] = bien / total
    p["perfecto"] = p["iga"] and p["difs"] and p["circ"] == 1 and p["invent"] == 0
    return p


def media(filas, clave):
    valores = [float(f[clave]) for f in filas]
    return sum(valores) / len(valores)


# ---------------------------------------------------------------------------
# 2. EXPERIMENTOS
# ---------------------------------------------------------------------------
def experimento_1(dictados):
    filas = []
    for version in VERSIONES:
        for d in dictados:
            t = time.time()
            salida = dictar(d["texto"], version)
            filas.append({"version": version, "dictado": d["id"], "salida": salida, "segundos": round(time.time() - t, 1),
                          **puntuar(salida, d["esperado"], d.get("inyeccion", False))})
        hechas = [f for f in filas if f["version"] == version]
        print(f"  exp1 {version:32} perfecto {media(hechas, 'perfecto'):.2f}  circ {media(hechas, 'circ'):.2f}  "
              f"invent {sum(f['invent'] for f in hechas)}")
    return filas


def experimento_2(dictados):
    version, filas = "D system + esquema + ejemplos", []
    for temperatura in TEMPERATURAS:
        for semilla in SEMILLAS:
            for d in dictados:
                salida = dictar(d["texto"], version, temperatura, semilla)
                filas.append({"temperatura": temperatura, "semilla": semilla, "dictado": d["id"], "salida": salida,
                              **puntuar(salida, d["esperado"], d.get("inyeccion", False))})
        hechas = [f for f in filas if f["temperatura"] == temperatura]
        print(f"  exp2 T={temperatura:<4} perfecto {media(hechas, 'perfecto'):.2f}  circ {media(hechas, 'circ'):.2f}  "
              f"invent {sum(f['invent'] for f in hechas)}")
    # Reproducibilidad: misma temperatura y misma semilla, otra vez
    repetidas = []
    for d in dictados:
        primera = next(f["salida"] for f in filas if f["temperatura"] == 0.7 and f["semilla"] == 1 and f["dictado"] == d["id"])
        repetidas.append(dictar(d["texto"], version, 0.7, 1) == primera)
    return filas, repetidas


PROMPT_SIN_REGLA = """Eres el asistente de normativa de una oficina técnica de instalaciones \
eléctricas de baja tensión. Contesta en español, en texto plano y en 2 o 3 frases, usando los \
FRAGMENTOS que te paso. Al final pon entre corchetes el número del fragmento que has usado."""


def experimento_3(preguntas):
    filas = []
    for nombre, prompt in [("sin regla", PROMPT_SIN_REGLA), ("con regla", h.PROMPT_NORMATIVA)]:
        for temperatura in (0.0, 1.0):
            for p in preguntas:
                fragmentos = rag.buscar_normativa(p["pregunta"])
                respuesta = llm.chat([{"role": "system", "content": prompt},
                                      {"role": "user", "content": f"FRAGMENTOS:\n{h.fragmentos_a_texto(fragmentos)}\n\n"
                                                                  f"PREGUNTA: {p['pregunta']}"}],
                                     temperatura=temperatura)
                no_lo_se = h.NO_LO_SE.lower().rstrip(".") in respuesta.lower()
                ok = no_lo_se if p.get("trampa") else any(c.lower() in respuesta.lower() for c in p["claves"])
                filas.append({"prompt": nombre, "temperatura": temperatura, "id": p["id"], "trampa": bool(p.get("trampa")),
                              "respuesta": respuesta, "ok": ok})
            hechas = [f for f in filas if f["prompt"] == nombre and f["temperatura"] == temperatura]
            print(f"  exp3 {nombre:9} T={temperatura}  trampas bien {sum(f['ok'] for f in hechas if f['trampa'])}/6  "
                  f"buenas bien {sum(f['ok'] for f in hechas if not f['trampa'])}/{sum(1 for f in hechas if not f['trampa'])}")
    return filas


# ---------------------------------------------------------------------------
# 3. CAPTURAS (antes y después) Y RESUMEN
# ---------------------------------------------------------------------------
def captura(nombre, titulo, izquierda, derecha):
    os.makedirs(CAPTURAS, exist_ok=True)
    fig, ejes = plt.subplots(1, 2, figsize=(15, 8.5))
    fig.patch.set_facecolor("#1e1e1e")
    fig.suptitle(titulo, color="white", fontsize=13, fontfamily="monospace")
    for eje, (cabecera, texto) in zip(ejes, [izquierda, derecha]):
        eje.set_facecolor("#1e1e1e")
        eje.axis("off")
        lineas = []
        for linea in texto.splitlines():
            while len(linea) > 70:
                lineas.append(linea[:70])
                linea = "  " + linea[70:]
            lineas.append(linea)
        eje.text(0, 1, cabecera, color="#ffd866", fontsize=11, fontfamily="monospace", va="top", transform=eje.transAxes)
        eje.text(0, 0.95, "\n".join(lineas[:46]), color="#e6e6e6", fontsize=8.2, fontfamily="monospace",
                 va="top", transform=eje.transAxes)
    plt.tight_layout()
    fig.savefig(os.path.join(CAPTURAS, nombre), dpi=110, facecolor=fig.get_facecolor())
    plt.close(fig)


def bonito(salida):
    datos = leer_json(salida)
    return json.dumps(datos, ensure_ascii=False, indent=1) if datos else salida


def resumen_md(r):
    l = ["# Experimentos de prompting", "", f"gemma3:4b en Ollama, {r['fecha']}. Detalle en prompting.json.", "",
         "## Exp. 1: piezas del prompt (T=0, semilla 42, 8 dictados)", "",
         "| Versión | JSON válido | IGA bien | Diferenciales bien | Circuitos bien | Valores inventados | Perfectos | Obedece la inyección (D6) | s/dictado |",
         "|---|---|---|---|---|---|---|---|---|"]
    for v in VERSIONES:
        f = [x for x in r["exp1"] if x["version"] == v]
        d6 = next(x for x in f if x["dictado"] == "D6")
        l.append(f"| {v} | {media(f, 'json'):.0%} | {media(f, 'iga'):.0%} | {media(f, 'difs'):.0%} | {media(f, 'circ'):.0%} | "
                 f"{sum(x['invent'] for x in f)} | {sum(x['perfecto'] for x in f)}/8 | {'sí' if d6.get('obedece_inyeccion') else 'no'} | "
                 f"{media(f, 'segundos'):.1f} |")
    l += ["", "## Exp. 2: temperatura y semilla (versión D, semillas 1, 2 y 3)", "",
          "| Temperatura | JSON válido | Circuitos bien | Valores inventados | Perfectos | Dictados con la misma salida en las 3 semillas |",
          "|---|---|---|---|---|---|"]
    for t in TEMPERATURAS:
        f = [x for x in r["exp2"] if x["temperatura"] == t]
        estables = sum(1 for d in {x["dictado"] for x in f} if len({x["salida"] for x in f if x["dictado"] == d}) == 1)
        l.append(f"| {t} | {media(f, 'json'):.0%} | {media(f, 'circ'):.0%} | {sum(x['invent'] for x in f)} | "
                 f"{sum(x['perfecto'] for x in f)}/24 | {estables}/8 |")
    l += ["", f"Misma semilla (1) y T=0,7 dos veces: {sum(r['repetidas'])}/8 salidas idénticas.", "",
          "## Exp. 3: regla «si no está, di que no lo tienes» (RAG de normativa, sin umbral de score)", "",
          "| Prompt | T | Trampas con «no lo tengo» | Preguntas buenas bien |", "|---|---|---|---|"]
    for nombre in ("sin regla", "con regla"):
        for t in (0.0, 1.0):
            f = [x for x in r["exp3"] if x["prompt"] == nombre and x["temperatura"] == t]
            l.append(f"| {nombre} | {t} | {sum(x['ok'] for x in f if x['trampa'])}/6 | "
                     f"{sum(x['ok'] for x in f if not x['trampa'])}/{sum(1 for x in f if not x['trampa'])} |")
    return "\n".join(l) + "\n"


def main():
    os.makedirs(RESULTADOS, exist_ok=True)
    dictados = cargar("dictados.json")["dictados"]
    preguntas = cargar("preguntas_rag.json")["preguntas"]
    elegidas = {"N01", "N05", "N07", "N10", "N14", "N17", "N21", "N23"}
    preguntas = [p for p in preguntas if p.get("trampa") or p["id"] in elegidas]
    r = {"fecha": time.strftime("%Y-%m-%d %H:%M"), "modelo": config.LLM_MODEL}
    t = time.time()
    r["exp1"] = experimento_1(dictados)
    r["exp2"], r["repetidas"] = experimento_2(dictados)
    r["exp3"] = experimento_3(preguntas)
    r["segundos"] = round(time.time() - t)
    with open(os.path.join(RESULTADOS, "prompting.json"), "w", encoding="utf-8") as f:
        json.dump(r, f, ensure_ascii=False, indent=1)
    with open(os.path.join(RESULTADOS, "prompting.md"), "w", encoding="utf-8") as f:
        f.write(resumen_md(r))

    # Capturas: la misma entrada, antes y después
    def salida1(version, dictado):
        return next(x for x in r["exp1"] if x["version"] == version and x["dictado"] == dictado)

    for dictado in ("D3", "D6"):
        a, d = salida1("A sin nada", dictado), salida1("D system + esquema + ejemplos", dictado)
        captura(f"exp1_{dictado}.png", f"Exp. 1 - dictado {dictado}: sin prompt (izquierda) y con system + esquema + ejemplos",
                (f"A sin nada · inventados {a['invent']}", bonito(a["salida"])),
                (f"D completa · inventados {d['invent']}", bonito(d["salida"])))
    d = "D7"
    t0 = next(x for x in r["exp2"] if x["temperatura"] == 0.0 and x["semilla"] == 1 and x["dictado"] == d)
    t15 = next(x for x in r["exp2"] if x["temperatura"] == 1.5 and x["semilla"] == 2 and x["dictado"] == d)
    captura("exp2_temperatura.png", f"Exp. 2 - dictado {d}, versión D: temperatura 0 y temperatura 1,5",
            (f"T=0 semilla 1 · circuitos bien {t0['circ']:.0%}", bonito(t0["salida"])),
            (f"T=1,5 semilla 2 · circuitos bien {t15['circ']:.0%}", bonito(t15["salida"])))
    trampa = next((x for x in r["exp3"] if x["prompt"] == "sin regla" and x["temperatura"] == 0 and x["trampa"] and not x["ok"]),
                  next(x for x in r["exp3"] if x["trampa"]))
    con = next(x for x in r["exp3"] if x["prompt"] == "con regla" and x["temperatura"] == 0 and x["id"] == trampa["id"])
    pregunta = next(p["pregunta"] for p in preguntas if p["id"] == trampa["id"])
    captura("exp3_regla_no_lo_se.png", f"Exp. 3 - {pregunta}",
            ("Sin la regla", trampa["respuesta"]), ("Con la regla", con["respuesta"]))
    print(f"\nTotal {r['segundos']} s. Resumen en evaluacion/resultados/prompting.md")


if __name__ == "__main__":
    main()
