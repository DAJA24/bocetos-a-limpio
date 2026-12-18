# -*- coding: utf-8 -*-
"""
=============================================================================
 EL PLANO: de los datos revisados al unifilar de verdad
=============================================================================
 El agente no dibuja. Los datos del cuadro, ya revisados y guardados, se pasan
 al motor de planos de la oficina (otro proyecto, determinista, sin modelo),
 que saca el PDF con el mismo formato que los planos hechos a mano en CAD.

 Aquí solo se traduce el cuadro al JSON que pide ese motor y se le llama.
 Si el motor no está en este ordenador (PLANOS_DIR), la app sigue igual y
 dice que el plano no está disponible.
=============================================================================
"""
import json
import os
import subprocess
import sys
import tempfile
import time

import config

MESES = ["ENERO", "FEBRERO", "MARZO", "ABRIL", "MAYO", "JUNIO", "JULIO", "AGOSTO",
         "SEPTIEMBRE", "OCTUBRE", "NOVIEMBRE", "DICIEMBRE"]


def disponible() -> bool:
    return os.path.exists(os.path.join(config.PLANOS_DIR, "src", "engine2.py"))


def _rotulo(texto: str) -> str:
    # El motor escribe el rótulo en vertical: los largos se parten en dos líneas por el espacio del medio
    texto = texto.strip()
    if len(texto) <= 20 or " " not in texto:
        return texto
    cortes = [i for i, letra in enumerate(texto) if letra == " "]
    medio = min(cortes, key=lambda i: abs(i - len(texto) / 2))
    return texto[:medio] + "\n" + texto[medio + 1:]


def a_topologia(cuadro: dict) -> dict:
    """El cuadro de la base de datos, en el formato del motor de planos."""
    def circuitos(lista):
        return [{"calibre": c["calibre"], "rotulo": _rotulo(c["rotulo"])} for c in lista]

    grupos = []
    if cuadro.get("sin_diferencial"):
        grupos.append({"diferencial": None, "circuitos": circuitos(cuadro["sin_diferencial"])})
    for dif in cuadro.get("diferenciales", []):
        grupos.append({"diferencial": {"calibre": dif["calibre"], "sensibilidad": f"{int(dif['ma'])} mA"},
                       "circuitos": circuitos(dif["circuitos"])})
    obra = (cuadro.get("obra") or "sin obra").strip()
    hoy = time.localtime()
    return {
        "proyecto": {"proyecto_cajetin": f"INSTALACIÓN ELÉCTRICA {obra.upper()}", "emplazamiento": obra,
                     "fecha": f"{MESES[hoy.tm_mon - 1]} {hoy.tm_year}",
                     "plano": f"CUADRO {(cuadro.get('tipo') or '').upper()}".strip(), "titulo_esquema": None},
        "cuadro": {"iga": {"calibre": cuadro["iga"]} if cuadro.get("iga") else None, "grupos": grupos},
    }


def generar_pdf(cuadro: dict) -> bytes:
    """Llama al motor y devuelve el PDF. Lanza RuntimeError con un mensaje claro si no puede."""
    if not disponible():
        raise RuntimeError("El motor de planos no está en este ordenador.")
    with tempfile.TemporaryDirectory() as carpeta:
        entrada, salida = os.path.join(carpeta, "cuadro.topo.json"), os.path.join(carpeta, "plano.pdf")
        with open(entrada, "w", encoding="utf-8") as f:
            json.dump(a_topologia(cuadro), f, ensure_ascii=False)
        motor = os.path.join(config.PLANOS_DIR, "src", "engine2.py")
        resultado = subprocess.run([sys.executable, "-X", "utf8", motor, entrada, salida],
                                   capture_output=True, text=True, timeout=60, cwd=config.PLANOS_DIR)
        if resultado.returncode != 0 or not os.path.exists(salida):
            raise RuntimeError("El motor de planos no ha podido dibujar este cuadro: "
                               + (resultado.stderr.strip().splitlines() or ["sin detalle"])[-1])
        with open(salida, "rb") as f:
            return f.read()
