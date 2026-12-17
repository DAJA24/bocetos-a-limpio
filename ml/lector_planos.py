# -*- coding: utf-8 -*-
"""
=============================================================================
 LECTOR DE PLANOS EN PDF  ->  de dónde salen los datos del ML y del archivo
=============================================================================
 Los planos unifilares de la oficina están en PDF exportado del CAD, así que el
 texto va dentro como texto (no es una foto). De cada plano saco:

   - el título del cajetín ("CUADRO GARAJE") -> el TIPO de cuadro (la etiqueta)
   - los calibres ("4x25 A") y las sensibilidades ("30 mA") con su posición
   - los rótulos de los circuitos

 y con las posiciones rehago el árbol IGA -> diferenciales -> circuitos:

   1. un calibre con una sensibilidad justo debajo es un DIFERENCIAL;
      los demás calibres son magnetotérmicos.
   2. el IGA es el magnetotérmico de arriba del todo, si está solo en su fila,
      separado del resto (>= 50 pt) y con al menos dos aparatos debajo. Si no,
      el cuadro no tiene IGA (los de ascensor suelen ir sin él).
   3. cada circuito cuelga del diferencial que tiene encima más cerca en
      horizontal, salvo que tenga uno justo debajo en la misma columna
      (magnetotérmico y diferencial en serie, típico de ascensores).
   4. cada línea de texto que no es un calibre se pega al magnetotérmico que
      tiene encima, un poco a su izquierda (los rótulos van en vertical).

 Lo comprobé con los 21 cuadros que ya tenía pasados a mano en JSON
 (ver docs/medicion.md): IGA bien en 20, nº de diferenciales en 19, nº de
 circuitos en 17 y rótulos en el 78 %. No es perfecto, y se dice.
=============================================================================
"""
import re
import unicodedata

import pymupdf

RE_CALIBRE = re.compile(r"^(\d)\s*[xX]\s*(\d{1,3}(?:[.,]\d)?)\s*A$")
RE_SENSIBILIDAD = re.compile(r"^(\d{1,4})\s*mA$")
# Textos del esquema que no son rótulos: secciones de cable, fases, potencias...
RE_NO_ROTULO = re.compile(
    r"(mm|MM)\s*²|mm2|^\d+\s*[xX]\s*\d|^[3]?F\s*\+\s*N|^N$|^\d+([.,]\d+)?\s*(k?W|kVA|V|m|A|mA)$"
    r"|^[\d,.\-–\s/]+$|RZ1|H07|ES07|^Cu$|^TT$|^PE$")


def sin_tildes(texto: str) -> str:
    return "".join(c for c in unicodedata.normalize("NFD", texto) if unicodedata.category(c) != "Mn")


def tipo_desde_titulo(titulo: str | None) -> str | None:
    """Título del cajetín -> tipo de cuadro. El orden importa: 'CUADRO GENERAL GARAJE' es de garaje."""
    if not titulo:
        return None
    t = sin_tildes(titulo.upper())
    reglas = [
        ("ascensor", ("ASCENSOR", "MONTACARGAS", "CABINA")),
        ("garaje", ("GARAJE", "EXTRACCION", "PARKING")),
        ("general", ("GENERAL", "C.G.B.T", "CGBT", "BAJA TENSION", "PRINCIPAL", "DISTRIBUCION",
                     "MANCOMUNIDAD", "URBANIZACION")),
        ("comunes", ("FINCA", "PORTAL", "ALUMBRADO", "PORTERIA", "COMUNES", "ESCALERA", "ESC.",
                     "TRASTEROS", "CHISCON", "GARITA", "COMUNIDAD", "SOTANO")),
        ("instalaciones", ("DEPURADORA", "PISCINA", "CALDERA", "CALEFACCION", "MAQUINAS", "GIMNASIO",
                           "VESTUARIO", "TENIS", "DESHUMECTADORA")),
    ]
    for tipo, palabras in reglas:
        if any(p in t for p in palabras):
            return tipo
    return None     # "ESQUEMA UNIFILAR", "CUADRO SECUNDARIO"...: sin etiqueta


def _textos(pagina):
    # Las coordenadas de get_text van sin girar; con rotation_matrix las paso a
    # como se ve el plano (casi todos están girados 270º).
    m = pagina.rotation_matrix
    for bloque in pagina.get_text("dict")["blocks"]:
        for linea in bloque.get("lines", []):
            for span in linea["spans"]:
                texto = span["text"].strip()
                if texto:
                    yield texto, pymupdf.Rect(span["bbox"]) * m, span["font"], span["size"]


def _calibre(polos, amperios) -> str:
    return f"{polos}x{amperios:g} A"


def leer_plano(ruta: str) -> dict:
    pagina = pymupdf.open(ruta)[0]
    esquema, cajetin = [], []
    for texto, r, fuente, tam in _textos(pagina):
        # El cajetín va en Calibri y el esquema en Arial
        (cajetin if "Calibri" in fuente else esquema).append((texto, r, tam))

    # Título del plano: el texto grande que va justo debajo de la etiqueta "PLANO:"
    titulo = None
    etiqueta = next((s for s in cajetin if sin_tildes(s[0].upper()).startswith("PLANO")), None)
    if etiqueta:
        valores = [s for s in cajetin if s[2] > 4.5 and 0 < s[1].y0 - etiqueta[1].y0 < 22
                   and s[1].x0 > etiqueta[1].x0]
        titulo = " ".join(s[0] for s in sorted(valores, key=lambda s: (s[1].y0, s[1].x0))) or None

    # 1. Calibres, sensibilidades y el resto de textos
    calibres, sensibilidades, otros = [], [], []
    for texto, r, _ in esquema:
        if m := RE_CALIBRE.match(texto):
            calibres.append({"polos": int(m.group(1)), "A": float(m.group(2).replace(",", ".")),
                             "x": r.x0, "y": r.y0, "ma": None})
        elif m := RE_SENSIBILIDAD.match(texto):
            sensibilidades.append({"ma": int(m.group(1)), "x": r.x0, "y": r.y0})
        else:
            otros.append((texto, r))
    for c in calibres:
        for s in sensibilidades:
            if abs(s["x"] - c["x"]) <= 12 and -3 <= s["y"] - c["y"] <= 22:
                c["ma"] = s["ma"]
                break
    difs = [c for c in calibres if c["ma"] is not None]
    mags = [c for c in calibres if c["ma"] is None]

    # 2. IGA
    iga = None
    if mags:
        arriba = min(calibres, key=lambda c: c["y"])
        if arriba["ma"] is None:
            misma_fila = [c for c in calibres if abs(c["y"] - arriba["y"]) < 25]
            resto = [c["y"] for c in calibres if c is not arriba]
            if len(misma_fila) == 1 and len(resto) >= 2 and min(resto) - arriba["y"] >= 50:
                iga = arriba
    circuitos = [c for c in mags if c is not iga]

    # 3. De qué diferencial cuelga cada circuito
    for c in circuitos:
        c["dif"] = None
        debajo = [d for d in difs if abs(d["x"] - c["x"]) <= 15 and 0 < d["y"] - c["y"] <= 250]
        if debajo:
            c["dif"] = min(debajo, key=lambda d: d["y"])
            continue
        encima = [d for d in difs if d["y"] < c["y"] - 5]
        if encima:
            c["dif"] = min(encima, key=lambda d: (abs(d["x"] - c["x"]), c["y"] - d["y"]))

    # 4. Rótulos
    for c in circuitos:
        c["lineas"] = []
    for texto, r in otros:
        if RE_NO_ROTULO.search(texto) or len(texto) < 2:
            continue
        candidatos = [c for c in circuitos if r.y0 > c["y"] + 5 and 0 < r.x0 - c["x"] < 60]
        if candidatos:
            c = min(candidatos, key=lambda c: (r.x0 - c["x"]) + 0.2 * (r.y0 - c["y"]))
            c["lineas"].append((r.x0, r.y0, texto))

    def circuito(c):
        return {"calibre": _calibre(c["polos"], c["A"]),
                "rotulo": " ".join(t for _, _, t in sorted(c["lineas"])).strip()}

    # De izquierda a derecha, como se lee el plano
    diferenciales = [{"calibre": _calibre(d["polos"], d["A"]), "ma": d["ma"],
                      "circuitos": [circuito(c) for c in sorted(circuitos, key=lambda c: c["x"]) if c["dif"] is d]}
                     for d in sorted(difs, key=lambda d: (d["x"], d["y"]))]
    return {
        "titulo": titulo,
        "tipo": tipo_desde_titulo(titulo),
        "iga": _calibre(iga["polos"], iga["A"]) if iga else None,
        "diferenciales": diferenciales,
        "sin_diferencial": [circuito(c) for c in sorted(circuitos, key=lambda c: c["x"]) if c["dif"] is None],
    }
