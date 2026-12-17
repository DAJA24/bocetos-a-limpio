# -*- coding: utf-8 -*-
"""
=============================================================================
 TROCEO (chunking) DE LA BASE DE CONOCIMIENTO
=============================================================================
 La base de conocimiento son 10 apuntes en markdown (base_conocimiento/): la
 parte del REBT que afecta a estos cuadros y los criterios de la oficina. Antes
 de meterlos en Qdrant hay que partirlos. Probé tres maneras
 (evaluacion/comparar_troceo.py):

   documento   cada apunte entero es un fragmento (10 fragmentos)
   fijo        trozos de 500 caracteres que se solapan 100 (lo típico de clase)
   secciones   un fragmento por apartado "## ", con el título del documento y
               del apartado delante; si un apartado pasa de 900 caracteres se
               parte por párrafos

 Me quedo con "secciones" (config.TROCEO): cada apartado habla de una sola
 cosa, así que el fragmento que se recupera es la respuesta y no un trozo
 cortado a mitad de frase. Las cifras, en docs/decisiones.md.
=============================================================================
"""
import os
import re

import config

MAX_SECCION = 900          # caracteres; un apartado más largo se parte por párrafos
TAM_FIJO, SOLAPE_FIJO = 500, 100


def leer_documentos(carpeta: str = config.BASE_CONOCIMIENTO) -> list[dict]:
    documentos = []
    for nombre in sorted(os.listdir(carpeta)):
        if nombre.endswith(".md"):
            with open(os.path.join(carpeta, nombre), encoding="utf-8") as f:
                texto = f.read()
            titulo = re.search(r"^# (.+)$", texto, re.M)
            documentos.append({"doc": nombre, "titulo": titulo.group(1).strip() if titulo else nombre,
                               "texto": texto})
    return documentos


def _por_documento(d):
    return [{"doc": d["doc"], "seccion": d["titulo"], "texto": d["texto"].strip()}]


def _fijo(d):
    texto, trozos, inicio = d["texto"].strip(), [], 0
    while inicio < len(texto):
        trozos.append({"doc": d["doc"], "seccion": f"caracteres {inicio}-{inicio + TAM_FIJO}",
                       "texto": texto[inicio:inicio + TAM_FIJO]})
        inicio += TAM_FIJO - SOLAPE_FIJO
    return trozos


def _por_secciones(d):
    trozos = []
    # Lo que va antes del primer "##" (título y fuente) no responde a nada: fuera
    for bloque in re.split(r"^## ", d["texto"], flags=re.M)[1:]:
        titulo, _, cuerpo = bloque.partition("\n")
        titulo = titulo.strip()
        # La cabecera va dentro del texto que se convierte en vector: así un
        # fragmento que dice "un diferencial por cada motor" sabe que es de garajes.
        cabecera = f"{d['titulo']} - {titulo}\n"
        partes, actual = [], ""
        for p in (p.strip() for p in cuerpo.split("\n\n")):
            if not p:
                continue
            if actual and len(actual) + len(p) > MAX_SECCION:
                partes.append(actual)
                actual = ""
            actual = (actual + "\n" + p).strip()
        if actual:
            partes.append(actual)
        trozos += [{"doc": d["doc"], "seccion": titulo, "texto": cabecera + p} for p in partes]
    return trozos


ESTRATEGIAS = {"documento": _por_documento, "fijo": _fijo, "secciones": _por_secciones}


def trocear(documentos: list[dict], estrategia: str = config.TROCEO) -> list[dict]:
    funcion = ESTRATEGIAS[estrategia]
    return [trozo for d in documentos for trozo in funcion(d)]


if __name__ == "__main__":
    docs = leer_documentos()
    for nombre in ESTRATEGIAS:
        trozos = trocear(docs, nombre)
        largos = [len(t["texto"]) for t in trozos]
        print(f"{nombre:10s} {len(trozos):4d} fragmentos · media {sum(largos) / len(largos):6.0f} "
              f"caracteres · máximo {max(largos)}")
