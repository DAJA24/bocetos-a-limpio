# -*- coding: utf-8 -*-
"""
=============================================================================
 ¿EL LECTOR DE PLANOS LEE BIEN?  ->  comparación con cuadros pasados a mano
=============================================================================
 Antes de entrenar nada con lo que saca lector_planos.py hay que saber cuánto
 se equivoca. Tengo 23 cuadros reales que pasé a mano a JSON (los casos de
 prueba de mi programa de planos). Para cada uno busco su PDF (mismo
 emplazamiento y título en el cajetín) y comparo IGA, diferenciales, circuitos,
 qué circuitos cuelgan de cada diferencial y rótulos.

 Uso:  python -m ml.validar_lector <carpeta_planos> <carpeta_json_a_mano>
 Los nombres de las obras no se imprimen (caso 01, caso 02...).
=============================================================================
"""
import glob
import json
import os
import re
import sys

from ml.lector_planos import leer_plano, sin_tildes

CARPETA_PLANOS, CARPETA_JSON = sys.argv[1], sys.argv[2]


def norm(t):
    return re.sub(r"[^a-z0-9]", "", sin_tildes((t or "").lower()))


def emplazamiento(ruta):
    # Solo para emparejar: el emplazamiento va en el cajetín debajo de "EMPLAZAMIENTO:"
    import pymupdf
    pagina = pymupdf.open(ruta)[0]
    m = pagina.rotation_matrix
    spans = [(s["text"].strip(), pymupdf.Rect(s["bbox"]) * m, s["size"])
             for b in pagina.get_text("dict")["blocks"] for ln in b.get("lines", []) for s in ln["spans"]
             if "Calibri" in s["font"] and s["text"].strip()]
    etiqueta = next((s for s in spans if sin_tildes(s[0].upper()).startswith("EMPLAZAMIENTO")), None)
    if not etiqueta:
        return ""
    return " ".join(s[0] for s in spans if s[2] > 4.5 and 0 < s[1].y0 - etiqueta[1].y0 < 22 and s[1].x0 > etiqueta[1].x0)


def a_mano(cuadro):
    # Del JSON hecho a mano: grupos (calibre del diferencial, nº de circuitos) y rótulos.
    # Ojo: hay grupos "en serie" (magnetotérmico + diferencial, un solo circuito)
    grupos, rotulos, n_circ, n_dif = [], [], 0, 0
    for g in cuadro.get("grupos", []):
        if isinstance(g.get("serie"), list):
            dif = next((e for e in g["serie"] if e.get("tipo") == "diferencial"), None)
            autos = [e for e in g["serie"] if e.get("tipo") == "automatico"]
            n_circ += len(autos)
            rotulos += [norm(g.get("rotulo_final", ""))] * len(autos)
            if dif:
                n_dif += 1
                grupos.append((dif["calibre"].replace(" ", ""), len(autos)))
        elif isinstance(g.get("diferencial"), dict):
            n_dif += 1
            cs = [c for c in g.get("circuitos", []) if c.get("calibre")]
            n_circ += len(cs)
            rotulos += [norm(c.get("rotulo", "")) for c in cs]
            grupos.append((g["diferencial"]["calibre"].replace(" ", ""), len(cs)))
        else:                         # circuitos que no cuelgan de ningún diferencial
            cs = [c for c in g.get("circuitos", []) if c.get("calibre")]
            n_circ += len(cs)
            rotulos += [norm(c.get("rotulo", "")) for c in cs]
    return sorted(grupos), rotulos, n_circ, n_dif


indice = {}
for dirpath, _, ficheros in os.walk(CARPETA_PLANOS):
    for f in ficheros:
        if f.lower().endswith(".pdf"):
            ruta = os.path.join(dirpath, f)
            plano = leer_plano(ruta)
            indice.setdefault((norm(emplazamiento(ruta)), norm(plano["titulo"])), plano)

total = {"iga": 0, "dif": 0, "circ": 0, "grupos": 0, "rot": 0, "rot_total": 0}
n = 0
print(f"{'caso':8} {'IGA a mano':>11} {'leído':>9} {'difs':>7} {'circuitos':>10} {'grupos':>7}")
for f in sorted(glob.glob(os.path.join(CARPETA_JSON, "*.json"))):
    d = json.load(open(f, encoding="utf-8"))
    p = indice.get((norm(d["proyecto"]["emplazamiento"]), norm(d["proyecto"]["plano"])))
    if p is None:
        continue                     # de ese caso no está el PDF
    n += 1
    grupos, rotulos, n_circ, n_dif = a_mano(d["cuadro"])
    iga_mano = (d["cuadro"].get("iga") or {}).get("calibre")
    circuitos = p["sin_diferencial"] + [c for x in p["diferenciales"] for c in x["circuitos"]]
    grupos_leidos = sorted((x["calibre"].replace(" ", ""), len(x["circuitos"])) for x in p["diferenciales"])
    ok = {"iga": norm(iga_mano) == norm(p["iga"]), "dif": n_dif == len(p["diferenciales"]),
          "circ": n_circ == len(circuitos), "grupos": grupos == grupos_leidos}
    leidos = [norm(c["rotulo"]) for c in circuitos]
    for r in rotulos:
        total["rot_total"] += 1
        if r in leidos:
            total["rot"] += 1
            leidos.remove(r)
    for k, v in ok.items():
        total[k] += v
    marca = lambda b: "ok" if b else "MAL"
    print(f"caso {n:02d}  {iga_mano or '-':>11} {p['iga'] or '-':>9} {n_dif:>3}/{len(p['diferenciales']):<3} "
          f"{n_circ:>4}/{len(circuitos):<4}  {marca(ok['grupos']):>5}")

print(f"\nCasos con PDF: {n}")
print(f"IGA bien:                 {total['iga']}/{n}")
print(f"Nº de diferenciales bien: {total['dif']}/{n}")
print(f"Nº de circuitos bien:     {total['circ']}/{n}")
print(f"Circuitos en su diferencial (todos los grupos bien): {total['grupos']}/{n}")
print(f"Rótulos leídos igual:     {total['rot']}/{total['rot_total']} ({total['rot'] / total['rot_total']:.0%})")
