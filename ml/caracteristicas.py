# -*- coding: utf-8 -*-
"""
=============================================================================
 DE CUADRO A NÚMEROS  ->  las columnas que ven los modelos de ML
=============================================================================
 Un cuadro (el árbol IGA -> diferenciales -> circuitos) se convierte en una
 fila de números. La MISMA función la usan:
   - extraer_dataset.py, con los cuadros sacados de los planos en PDF
   - el agente, con el cuadro leído del boceto
 Así el modelo recibe en el agente exactamente lo mismo con lo que aprendió.

 Dos grupos de columnas:
   eléctricas  cuántos circuitos y diferenciales, cuántos de 4 polos, suma y
               máximo de amperios, cuántos diferenciales de 30 y de 300 mA...
   rótulos     cuántos circuitos tienen palabras de cada familia (alumbrado,
               ascensor, garaje...). Las familias las saqué de los rótulos más
               repetidos en los 532 planos (Ascensor, Emergencias, T.V.,
               Telefonillo, Caldera, Extracción...).
=============================================================================
"""
import unicodedata

FAMILIAS = {
    "alumbrado": ["alum", "luz", "ilumin", "focos", "apliques", "pantallas", "pasillo", "rellano", "24h", "reloj"],
    "emergencia": ["emerg"],
    "enchufe": ["ench", "toma", "usos varios", "u.v"],
    "ascensor": ["ascen", "asc.", "cabina", "maniobra", "montac", "foso", "hueco", "rosario", "salvaescal", "elevador"],
    "garaje": ["garaje", "extrac", "ventil", "puerta", "achique", "monox", "co2", "co ", "deteccion", "rampa", "semaforo"],
    "telecom": ["t.v", "tv", "antena", "telefon", "portero", "riti", "rits", "video", "telecom"],
    "agua": ["bomba", "presion", "depurad", "piscina", "riego", "aljibe", "fuente"],
    "calefaccion": ["calef", "calder", "a.c.s", "termo", "solar", "quemador", "climat", "a/acond", "aire acond"],
    "cuadro": ["cuadro", "subcuadro", "secundario", "linea"],
    "reserva": ["reserva"],
}

COLUMNAS_ELECTRICAS = ["n_circuitos", "n_diferenciales", "n_tetrapolares", "suma_A", "max_A", "media_A",
                       "dif_30", "dif_300", "max_A_dif"]
COLUMNAS_ROTULOS = ["rot_" + f for f in FAMILIAS]
# El IGA también ayuda a saber el tipo (los generales llevan IGA grande, los
# ascensores a menudo no llevan): con él la validación sube de 0,69 a 0,73 de F1.
COLUMNAS_TIPO = COLUMNAS_ELECTRICAS + ["iga_A", "iga_polos"] + COLUMNAS_ROTULOS

# Para estimar el IGA: lo eléctrico del cuadro + los polos del IGA leído (que se ven en el boceto)
COLUMNAS_IGA = ["n_circuitos", "n_diferenciales", "n_tetrapolares", "suma_A", "max_A", "max_A_dif", "iga_polos"]


def _normalizar(texto: str) -> str:
    t = unicodedata.normalize("NFD", (texto or "").lower())
    return "".join(c for c in t if unicodedata.category(c) != "Mn") + " "


def amperios(calibre: str) -> float:
    # "4x25 A" -> 25.0
    return float(calibre.lower().split("x")[1].replace("a", "").strip())


def polos(calibre: str) -> int:
    return int(calibre.lower().split("x")[0])


def circuitos_de(cuadro: dict) -> list[dict]:
    return cuadro.get("sin_diferencial", []) + [c for d in cuadro["diferenciales"] for c in d["circuitos"]]


def rasgos(cuadro: dict) -> dict:
    circuitos = circuitos_de(cuadro)
    difs = cuadro["diferenciales"]
    amps = [amperios(c["calibre"]) for c in circuitos]
    fila = {
        "n_circuitos": len(circuitos),
        "n_diferenciales": len(difs),
        "n_tetrapolares": sum(1 for c in circuitos if polos(c["calibre"]) >= 3),
        "suma_A": sum(amps),
        "max_A": max(amps, default=0.0),
        "media_A": sum(amps) / len(amps) if amps else 0.0,
        "dif_30": sum(1 for d in difs if d["ma"] <= 30),
        "dif_300": sum(1 for d in difs if d["ma"] >= 300),
        "max_A_dif": max((amperios(d["calibre"]) for d in difs), default=0.0),
        "iga_polos": polos(cuadro["iga"]) if cuadro.get("iga") else 0,
        "iga_A": amperios(cuadro["iga"]) if cuadro.get("iga") else 0.0,   # 0 = sin IGA
    }
    textos = [_normalizar(c["rotulo"]) for c in circuitos]
    for familia, palabras in FAMILIAS.items():
        fila["rot_" + familia] = sum(1 for t in textos if any(p in t for p in palabras))
    return fila
