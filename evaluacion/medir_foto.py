# -*- coding: utf-8 -*-
"""
=============================================================================
 MEDICIÓN DE LA LECTURA DE LA FOTO  ->  evaluacion/resultados/foto.md
=============================================================================
 Bocetos reales a mano con su plano ya hecho al lado (el PDF del CAD es la
 respuesta correcta). Para cada foto se mide:

   - lo que acierta cada lector por separado
   - lo que queda después de compararlos: datos FIRMES (sin "?") y DUDAS

 Lo que importa no es solo acertar: es que lo que está mal NO pase como firme.
 Un dato firme que no está en el plano es un error silencioso.

 Las fotos son de obras reales y no se suben: la carpeta va en FOTOS_PRUEBA
 (.env) y las parejas foto -> plano en evaluacion/fotos_prueba.local.json.

 Uso:  python -m evaluacion.medir_foto
=============================================================================
"""
import json
import os
import re
import time

import pymupdf

import agente
import config
import vision

AQUI = os.path.dirname(os.path.abspath(__file__))


def piezas(texto: str, solo_firmes: bool = False):
    """(calibres, sensibilidades, rótulos) de un texto en el formato del agente."""
    cal, ma, rot = [], [], []
    for linea in texto.splitlines():
        for polos, amp, duda in re.findall(r"(\d)\s*[xX]\s*(\d{1,3})\s*(\?)?", linea):
            if not (solo_firmes and duda):
                cal.append(f"{polos}x{amp}")
        for valor, duda in re.findall(r"(\d{2,3})(\?)?\s*mA", linea):
            if not (solo_firmes and duda):
                ma.append(valor)
        if linea.startswith("- "):
            rot.append(re.sub(r"^-\s*\d\s*[xX]\s*\d+\??\s*A\s*", "", linea))
    return cal, ma, rot


def verdad(pdf: str):
    texto = pymupdf.open(pdf)[0].get_text().split("INSTALACIÓN ELÉCTRICA")[0]
    cal = [f"{p}x{a}" for p, a in re.findall(r"(\d)\s*[xX]\s*(\d{1,3})\s*A", texto)]
    ma = re.findall(r"(\d{2,3})\s*mA", texto)
    return cal, ma


def aciertos(reales: list, leidos: list) -> tuple[int, int]:
    """(cuántos reales salen, cuántos leídos sobran), contando repetidos."""
    resto, n = list(leidos), 0
    for valor in reales:
        if valor in resto:
            resto.remove(valor)
            n += 1
    return n, len(resto)


def medir():
    with open(os.path.join(AQUI, "fotos_prueba.local.json"), encoding="utf-8") as f:
        parejas = json.load(f)
    filas, total, detalle = [], {}, []
    for n, (foto, pdf) in enumerate(parejas.items(), 1):
        with open(os.path.join(config.FOTOS_PRUEBA, foto), "rb") as f:
            imagen = vision.abrir(f.read())
        vision.FALLOS.clear()
        real_cal, real_ma = verdad(os.path.join(config.FOTOS_PRUEBA, pdf))
        t0 = time.time()
        nube = vision.leer_nube_cuadro(imagen, 0)
        t_nube = time.time() - t0
        t0 = time.time()
        giro, rapido = vision.elegir_giro(imagen, nube)
        local = vision._leer_como_cuadro(vision.leer_local, imagen, giro)[0] or rapido
        t_local = time.time() - t0
        textos = {"nube": vision.cuadro_a_texto(nube) if nube else "",
                  "local": vision.cuadro_a_texto(local) if local else ""}
        notas = []
        if nube and local:
            textos["estrictos"], _ = vision.comparar(local, nube)          # cualquier desacuerdo es duda
            textos["comparados"], cuenta = vision.comparar(local, nube, manda_a=config.VISION_MANDA_LOCAL)
            notas = cuenta["notas"]
        else:
            textos["estrictos"] = textos["comparados"] = textos["nube"] or textos["local"]
        for nombre, texto in textos.items():
            firmes = nombre in ("comparados", "estrictos")
            cal, ma, _ = piezas(texto, solo_firmes=firmes)
            bien_c, mal_c = aciertos(real_cal, cal)
            bien_m, mal_m = aciertos(real_ma, ma)
            dudas = texto.count("?") if firmes else 0
            t = total.setdefault(nombre, [0] * 7)
            for i, v in enumerate((bien_c, len(real_cal), mal_c, bien_m, len(real_ma), mal_m, dudas)):
                t[i] += v
            filas.append(f"| {n} | {nombre} | {bien_c}/{len(real_cal)} | {mal_c} | {bien_m}/{len(real_ma)} | {mal_m} | "
                         f"{dudas if firmes else '-'} |")
        detalle.append({"foto": foto, "giro": giro, "textos": textos, "notas": notas,
                        "real_calibres": real_cal, "real_ma": real_ma,
                        "segundos": {"nube": round(t_nube), "local": round(t_local)}})
        print(f"boceto {n}: giro {giro}°, nube {t_nube:.0f} s, local {t_local:.0f} s (con los 4 giros), "
              f"{len(notas)} desacuerdos", flush=True)
    lineas = ["# Lectura de la foto: dos lectores y comparación", "",
              f"Local: `{config.VISION_LOCAL_MODEL}` · Nube: `{config.VISION_NUBE_MODEL}` · {len(parejas)} bocetos reales",
              "", "En «comparados» solo cuentan los datos firmes (sin `?`); lo dudoso lo pregunta el agente.", "",
              "| Boceto | Quién | Calibres bien | Calibres de más | mA bien | mA de más | Dudas |", "|---|---|---|---|---|---|---|",
              *filas, "", "| Total | Calibres bien | Calibres de más | mA bien | mA de más | Dudas |", "|---|---|---|---|---|---|"]
    for nombre, t in total.items():
        lineas.append(f"| {nombre} | {t[0]}/{t[1]} | {t[2]} | {t[3]}/{t[4]} | {t[5]} | {t[6] if nombre in ('comparados', 'estrictos') else '-'} |")
    salida = os.path.join(AQUI, "resultados", "foto.md")
    with open(salida, "w", encoding="utf-8") as f:
        f.write("\n".join(lineas) + "\n")
    print("\n".join(lineas[-len(total) - 2:]))
    print("->", salida)
    # las lecturas completas, para enseñarlas: llevan rótulos de obras reales y no se suben
    with open(os.path.join(AQUI, "foto_detalle.local.json"), "w", encoding="utf-8") as f:
        json.dump(detalle, f, ensure_ascii=False, indent=1)


if __name__ == "__main__":
    medir()
