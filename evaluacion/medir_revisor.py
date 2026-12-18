# -*- coding: utf-8 -*-
"""
=============================================================================
 MEDICIÓN DE LA FOTO CON UN LECTOR Y UN REVISOR -> evaluacion/resultados/foto_revisor.md
=============================================================================
 Es el montaje que usa el agente: Qwen 4 lee la foto y Gemini Decisions revisa
 cada dato (vision.leer_foto). Mide, contra el plano hecho en CAD de cada boceto:

   - datos FIRMES que están bien y datos firmes FALSOS (lo que no puede pasar)
   - DUDAS que quedan para el agente
   - segundos por foto y el giro elegido

 Usa las respuestas correctas que deja evaluacion.medir_foto en
 evaluacion/foto_detalle.local.json (las fotos son de obras reales y no se suben).

 Uso:  python -m evaluacion.medir_revisor            lee las fotos otra vez
       python -m evaluacion.medir_revisor --guardado  solo escribe el resumen de la última medición
=============================================================================
"""
import json
import os
import sys
import time

import config
import vision
from evaluacion import medir_foto

DETALLE = os.path.join(os.path.dirname(__file__), "foto_detalle.local.json")
SALIDA = os.path.join(os.path.dirname(__file__), "resultados", "foto_revisor.md")


def medir(bocetos: list) -> None:
    """Lee cada foto con el montaje del agente y apunta el resultado en el propio boceto."""
    for boceto in bocetos:
        with open(os.path.join(config.FOTOS_PRUEBA, boceto["foto"]), "rb") as f:
            foto = f.read()
        inicio = time.time()
        r = vision.leer_foto(foto)
        calibres, ma, _ = medir_foto.piezas(r["texto"], True)          # True: solo los datos firmes
        bien_cal, falsos_cal = medir_foto.aciertos(boceto["real_calibres"], calibres)
        bien_ma, falsos_ma = medir_foto.aciertos(boceto["real_ma"], ma)
        boceto["rev"] = {
            "texto": r["texto"], "leido": r.get("leido", ""), "notas": r["notas"], "detalle": r.get("revisor", []),
            "seg": round(time.time() - inicio, 1), "giro": r["giro"], "lectores": r["lectores"],
            "firmes": r["iguales"], "dudas": r["datos"] - r["iguales"],
            "bien_cal": bien_cal, "falsos_cal": falsos_cal, "bien_ma": bien_ma, "falsos_ma": falsos_ma,
        }
        print(boceto["foto"], boceto["rev"]["firmes"], "firmes,", boceto["rev"]["dudas"], "dudas,",
              boceto["rev"]["seg"], "s", flush=True)


def resumen(bocetos: list) -> str:
    lineas = ["# Lectura de la foto: un lector y un revisor", "",
              f"Lector: `{config.VISION_LOCAL_MODEL}` · Revisor: `{config.VISION_JUEZ_MODEL}` "
              f"(umbral {config.VISION_JUEZ_UMBRAL}) · {len(bocetos)} bocetos reales", "",
              "Solo cuentan los datos firmes (sin `?`); lo dudoso lo pregunta el agente.", "",
              "| Boceto | Calibres bien | Calibres falsos | mA bien | mA falsos | Dudas | Giro | Segundos |",
              "|---|---|---|---|---|---|---|---|"]
    total = dict.fromkeys(("bien_cal", "falsos_cal", "bien_ma", "falsos_ma", "dudas", "cal", "ma"), 0)
    for n, boceto in enumerate(bocetos, 1):
        rev = boceto["rev"]
        cal, ma = len(boceto["real_calibres"]), len(boceto["real_ma"])
        lineas.append(f"| {n} | {rev['bien_cal']}/{cal} | {rev['falsos_cal']} | {rev['bien_ma']}/{ma} | "
                      f"{rev['falsos_ma']} | {rev['dudas']} | {rev['giro']}° | {rev['seg']} |")
        for clave in ("bien_cal", "falsos_cal", "bien_ma", "falsos_ma", "dudas"):
            total[clave] += rev[clave]
        total["cal"] += cal
        total["ma"] += ma
    lineas.append(f"| **Total** | **{total['bien_cal']}/{total['cal']}** | **{total['falsos_cal']}** | "
                  f"**{total['bien_ma']}/{total['ma']}** | **{total['falsos_ma']}** | **{total['dudas']}** | | |")
    lineas += ["", f"Datos firmes y correctos: {total['bien_cal'] + total['bien_ma']} de {total['cal'] + total['ma']}. "
               f"Datos falsos como firmes: {total['falsos_cal'] + total['falsos_ma']}.", ""]
    return "\n".join(lineas)


if __name__ == "__main__":
    with open(DETALLE, encoding="utf-8") as f:
        bocetos = json.load(f)
    if "--guardado" not in sys.argv:
        medir(bocetos)
        with open(DETALLE, "w", encoding="utf-8") as f:
            json.dump(bocetos, f, ensure_ascii=False, indent=1)
    with open(SALIDA, "w", encoding="utf-8") as f:
        f.write(resumen(bocetos))
    print("->", SALIDA)
