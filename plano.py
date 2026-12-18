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
            pdf = f.read()
    return pdf if config.PLANO_CAJETIN_ORIGINAL else cajetin_neutro(pdf)


def cajetin_neutro(pdf: bytes) -> bytes:
    """El motor dibuja el cajetín de la oficina tal cual (empresa, logotipo, firma y
    nombre del técnico). Fuera de la oficina eso no se enseña: se borran por su sitio
    en el cajetín (no por lo que ponga) y la empresa pasa a ser un texto neutro."""
    import fitz
    doc = fitz.open(stream=pdf, filetype="pdf")
    for pagina in doc:
        alto = pagina.rect.height
        palabras = [p for p in pagina.get_text("words") if p[1] > alto * 0.75]

        def etiqueta(texto):
            return next((p for p in palabras if p[4].upper().startswith(texto)), None)

        empresa, emplazamiento, tecnico = etiqueta("EMPRESA"), etiqueta("EMPLAZAMIENTO"), etiqueta("INGENIERO")
        fuera, valor, celda, logos = [], [], [], []
        if empresa and emplazamiento:      # el valor de la empresa: lo que hay entre las dos etiquetas
            valor = [p for p in palabras if empresa[1] + 1 < p[1] < emplazamiento[1] - 1 and p is not empresa]
            fuera += valor + [empresa]     # la etiqueta se pisa con el nombre: se quita y se vuelve a escribir
        if tecnico:                        # el rótulo, el nombre y el número de colegiado: esa celda entera
            celda = [p for p in palabras if p[1] >= tecnico[1] - 1 and p[0] >= tecnico[0] - 12]
            fuera += celda
        for p in fuera:
            pagina.add_redact_annot(fitz.Rect(p[:4]), fill=False)      # sin pintar encima: solo se quita el texto
        for imagen in pagina.get_images(full=True):          # logotipo y firma
            for rect in pagina.get_image_rects(imagen[0]):
                if rect.y0 > alto * 0.75:
                    pagina.add_redact_annot(rect, fill=False)
                    logos.append(fitz.Rect(rect))
        pagina.apply_redactions(images=fitz.PDF_REDACT_IMAGE_REMOVE, graphics=fitz.PDF_REDACT_LINE_ART_NONE)
        if empresa and emplazamiento:
            pagina.insert_text((empresa[0], empresa[3] - (empresa[3] - empresa[1]) * 0.22), "EMPRESA:",
                               fontsize=(empresa[3] - empresa[1]) * 0.86, fontname="helv")
        if valor:                          # el texto neutro, donde estaba el nombre
            x, y0, y1 = min(p[0] for p in valor), min(p[1] for p in valor), max(p[3] for p in valor)
            pagina.insert_text((x, y1 - (y1 - y0) * 0.22), config.PLANO_EMPRESA, fontsize=(y1 - y0) * 0.86, fontname="helv")
        # y para que el cajetín no quede a medias: una marca propia donde iba el logotipo y el autor donde iba la firma
        if logos:
            hueco = max(logos, key=lambda r: r.width)
            cx, cy, u = hueco.x0 + hueco.height * 0.55, (hueco.y0 + hueco.y1) / 2, hueco.height * 0.26
            forma = pagina.new_shape()                 # un interruptor dibujado: línea, contacto abierto y borne
            forma.draw_line((cx, cy - u * 1.5), (cx, cy - u * 0.5))
            forma.draw_line((cx, cy + u * 0.5), (cx + u * 0.7, cy - u * 0.55))
            forma.draw_line((cx, cy + u * 0.5), (cx, cy + u * 1.5))
            forma.draw_circle((cx, cy + u * 0.5), u * 0.13)
            forma.finish(color=(0.12, 0.16, 0.2), width=1.1)
            forma.commit()
            x, sitio = cx + u * 1.3, hueco.x1 - (cx + u * 1.3) - 2
            cuerpo = min(hueco.height * 0.3, hueco.height * 0.3 * sitio
                         / fitz.get_text_length(config.PLANO_MARCA, fontname="hebo", fontsize=hueco.height * 0.3))
            pagina.insert_text((x, cy + cuerpo * 0.1), config.PLANO_MARCA, fontsize=cuerpo, fontname="hebo")
            pagina.insert_text((x, cy + cuerpo * 1.0), config.PLANO_MARCA_PIE, fontsize=cuerpo * 0.62, fontname="helv",
                               color=(0.35, 0.4, 0.45))
        if celda:
            x0, x1 = min(p[0] for p in celda), max(p[2] for p in celda)
            alto_rotulo = tecnico[3] - tecnico[1]
            lineas = sorted({round(p[3], 0) for p in celda if p[1] > tecnico[3]})        # nombre y, debajo, colegiado
            textos = [(tecnico[3], "AUTOR", alto_rotulo, "helv")]
            if lineas:
                textos.append((lineas[0], config.PLANO_AUTOR, alto_rotulo * 1.25, "hebo"))
            if len(lineas) > 1:
                textos.append((lineas[-1], config.PLANO_AUTOR_PIE, alto_rotulo, "helv"))
            for y, texto, cuerpo, fuente in textos:
                cuerpo *= 0.86
                ancho = fitz.get_text_length(texto, fontname=fuente, fontsize=cuerpo)
                if ancho > x1 - x0:                    # que no se salga de la celda
                    cuerpo, ancho = cuerpo * (x1 - x0) / ancho, x1 - x0
                pagina.insert_text(((x0 + x1 - ancho) / 2, y - cuerpo * 0.25), texto, fontsize=cuerpo, fontname=fuente)
    return doc.tobytes(garbage=3, deflate=True)
