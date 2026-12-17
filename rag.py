# -*- coding: utf-8 -*-
"""
=============================================================================
 CAPA VECTORIAL (Qdrant + embeddings locales)  ->  la "R" de RAG
=============================================================================
 Tres colecciones, cada una con el MISMO ID que su fila en SQLite:

   cuadros    un punto por cuadro del archivo. Vector = el cuadro contado en
              texto. Para encontrar cuadros PARECIDOS al que se está revisando.
   rotulos    un punto por rótulo distinto de cada tipo de cuadro. Para pasar
              un rótulo mal leído o abreviado al que se usa en el archivo.
   normativa  un punto por fragmento de la base de conocimiento (REBT y
              criterios de la oficina, troceado por apartados: troceo.py).
              Para contestar preguntas y para justificar los errores de la
              revisión con su fuente.

 cuadros y rotulos llevan el TIPO de cuadro en el payload para filtrar
 (búsqueda híbrida: significado + filtro exacto). Qdrant solo devuelve
 (id, score); los datos se leen después de SQLite.
=============================================================================
"""
import atexit
import shutil

import ollama
from qdrant_client import QdrantClient, models

import config
import db

_ollama = ollama.Client(host=config.OLLAMA_HOST)
_qdrant = None

COL_CUADROS, COL_ROTULOS, COL_NORMATIVA = "cuadros", "rotulos", "normativa"
COLECCIONES = (COL_CUADROS, COL_ROTULOS, COL_NORMATIVA)
LOTE = 64          # embeddings y upserts por lotes: de uno en uno era muy lento


def qdrant() -> QdrantClient:
    # Se abre la primera vez que hace falta. En modo local solo un proceso puede
    # tener abierta la carpeta, así que no lo abro al importar el módulo.
    global _qdrant
    if _qdrant is None:
        _qdrant = QdrantClient(url=config.QDRANT_URL) if config.QDRANT_URL else QdrantClient(path=config.QDRANT_PATH)
        atexit.register(_qdrant.close)
    return _qdrant


# ---------------------------------------------------------------------------
# 1. DE TEXTO A VECTOR
# ---------------------------------------------------------------------------
def cuadro_a_texto(cuadro: dict) -> str:
    # El embedding se calcula sobre texto: lo que no esté aquí el buscador no lo ve.
    # Van los rótulos y las sensibilidades; los calibres de cada circuito no,
    # casi no cambian el significado y alargan mucho el texto.
    partes = [f"Cuadro de {cuadro['tipo']}" + (f" con IGA {cuadro['iga']}." if cuadro.get("iga") else " sin IGA.")]
    for dif in cuadro["diferenciales"]:
        rotulos = ", ".join(c["rotulo"] for c in dif["circuitos"] if c["rotulo"]) or "circuitos sin rótulo"
        partes.append(f"Diferencial de {dif['ma']} mA con {rotulos}.")
    return " ".join(partes)


def embeddings(textos: list[str], es_consulta: bool = False, modelo: str | None = None) -> list[list[float]]:
    modelo = modelo or config.EMBEDDING_MODEL
    # nomic-embed-text se entrenó con prefijos que distinguen lo guardado de la consulta
    prefijo = ""
    if modelo.startswith("nomic"):
        prefijo = "search_query: " if es_consulta else "search_document: "
    elif modelo.startswith("embeddinggemma"):
        # los que pone Google en su guía de EmbeddingGemma 2 para búsqueda
        prefijo = "task: search result | query: " if es_consulta else "title: none | text: "
    vectores = []
    for i in range(0, len(textos), LOTE):
        lote = [prefijo + t for t in textos[i:i + LOTE]]
        vectores += _ollama.embed(model=modelo, input=lote, options={"num_ctx": 2048}).embeddings
    return vectores


def embedding(texto: str, es_consulta: bool = False) -> list[float]:
    return embeddings([texto], es_consulta)[0]


# ---------------------------------------------------------------------------
# 2. COLECCIONES E INDEXADO
# ---------------------------------------------------------------------------
def borrar_indice_local() -> None:
    # Para rehacer el índice desde cero en modo local, lo más seguro es borrar la
    # carpeta entera: en Windows, delete_collection no borra los ficheros y al
    # cambiar de modelo (de 768 a 1024 dimensiones) volvían los vectores viejos.
    global _qdrant
    if config.QDRANT_URL:
        return
    if _qdrant is not None:
        _qdrant.close()
        _qdrant = None
    shutil.rmtree(config.QDRANT_PATH, ignore_errors=True)


def crear_colecciones(reiniciar: bool = False) -> None:
    dimension = len(embedding("prueba"))       # 768 con nomic, 1024 con bge-m3
    cliente = qdrant()
    for nombre in COLECCIONES:
        if cliente.collection_exists(nombre):
            # Otro modelo de embedding (otro tamaño): hay que crearla de nuevo
            if cliente.get_collection(nombre).config.params.vectors.size != dimension:
                cliente.delete_collection(nombre)
            elif reiniciar:
                # La vacío en vez de borrarla: en modo local y en Windows,
                # delete_collection no borra los ficheros y vuelven los puntos viejos.
                cliente.delete(nombre, points_selector=models.FilterSelector(filter=models.Filter()))
        if not cliente.collection_exists(nombre):
            cliente.create_collection(nombre, vectors_config=models.VectorParams(
                size=dimension, distance=models.Distance.COSINE))


def _subir(coleccion: str, ids: list[int], textos: list[str], payloads: list[dict]) -> None:
    vectores = embeddings(textos)
    for i in range(0, len(ids), LOTE):
        qdrant().upsert(coleccion, points=[
            models.PointStruct(id=pid, vector=v, payload=p)
            for pid, v, p in zip(ids[i:i + LOTE], vectores[i:i + LOTE], payloads[i:i + LOTE])])


def indexar_cuadros(cuadros: list[dict]) -> None:
    _subir(COL_CUADROS, [c["id"] for c in cuadros], [cuadro_a_texto(c) for c in cuadros],
           [{"tipo": c["tipo"], "obra": c["obra"]} for c in cuadros])


def indexar_rotulos(rotulos: list[dict]) -> None:
    if rotulos:
        _subir(COL_ROTULOS, [r["id"] for r in rotulos], [r["rotulo"] for r in rotulos],
               [{"tipo": r["tipo"]} for r in rotulos])


def indexar_fragmentos(fragmentos: list[dict]) -> None:
    _subir(COL_NORMATIVA, [f["id"] for f in fragmentos], [f["texto"] for f in fragmentos],
           [{"doc": f["doc"]} for f in fragmentos])


def desindexar_cuadro(cuadro_id: int) -> None:
    qdrant().delete(COL_CUADROS, points_selector=models.PointIdsList(points=[cuadro_id]))


def contar() -> dict:
    return {nombre: qdrant().count(nombre).count for nombre in COLECCIONES}


# ---------------------------------------------------------------------------
# 3. BÚSQUEDAS
# ---------------------------------------------------------------------------
def _filtro_tipo(tipo):
    if not tipo:
        return None
    return models.Filter(must=[models.FieldCondition(key="tipo", match=models.MatchValue(value=tipo))])


def buscar_cuadros(consulta: str, tipo: str | None = None, limite: int = 3) -> list[dict]:
    # El filtro se aplica DURANTE la búsqueda: salen 'limite' cuadros del tipo
    respuesta = qdrant().query_points(COL_CUADROS, query=embedding(consulta, es_consulta=True),
                                      query_filter=_filtro_tipo(tipo), limit=limite)
    scores = {p.id: p.score for p in respuesta.points}
    cuadros = db.obtener_cuadros_por_ids(list(scores))
    for c in cuadros:
        c["score"] = round(scores[c["id"]], 4)
    return cuadros


def buscar_rotulo(rotulo: str, tipo: str | None = None, limite: int = 5) -> list[dict]:
    respuesta = qdrant().query_points(COL_ROTULOS, query=embedding(rotulo, es_consulta=True),
                                      query_filter=_filtro_tipo(tipo), limit=limite)
    filas = db.rotulos_por_ids([p.id for p in respuesta.points])
    return [{"rotulo": filas[p.id]["rotulo"], "veces": filas[p.id]["veces"], "score": round(p.score, 4)}
            for p in respuesta.points if p.id in filas]


def buscar_normativa(pregunta: str, limite: int = config.FRAGMENTOS_NORMATIVA) -> list[dict]:
    respuesta = qdrant().query_points(COL_NORMATIVA, query=embedding(pregunta, es_consulta=True), limit=limite)
    filas = db.fragmentos_por_ids([p.id for p in respuesta.points])
    return [{**filas[p.id], "score": round(p.score, 4)} for p in respuesta.points if p.id in filas]
