# -*- coding: utf-8 -*-
"""
=============================================================================
 API FLASK: la oficina técnica en pequeño
=============================================================================
 Páginas:
   GET  /                      archivo de cuadros + pasar a limpio con el agente
   GET  /cuadro/<id>           ficha de un cuadro del archivo

 API JSON:
   GET    /api/cuadros?tipo=&obra=   listado con filtros            (SQLite)
   GET    /api/cuadros/<id>          un cuadro                      (SQLite)
   DELETE /api/cuadros/<id>          borrar          (SQLite + borrar de Qdrant)
   GET    /api/buscar?q=&tipo=       cuadros por significado        (Qdrant)
   GET    /api/rotulo?q=&tipo=       rótulos del archivo parecidos  (Qdrant)
   GET    /api/normativa?q=          pregunta a la base de conocimiento (Qdrant + gemma3)
   POST   /api/agente                conversar con el agente
   POST   /api/agente/foto           la foto del boceto: la lee un modelo y otro revisa cada dato
   POST   /api/agente/guardar        guardar el cuadro revisado  (SQLite + Qdrant)

 Arrancar:  python app.py   ->  http://localhost:8000
=============================================================================
"""
import csv
import io
import logging

from flask import Flask, Response, jsonify, render_template, request

import agente
import config
import db
import herramientas
import plano
import rag
import vision

logging.basicConfig(level=logging.INFO, format="[%(name)s] %(message)s")
logging.getLogger("httpx").setLevel(logging.WARNING)   # sin una línea por cada llamada a Ollama
log = logging.getLogger("app")
app = Flask(__name__)
# detrás de un proxy https (Tailscale serve) los enlaces tienen que salir con https, no http
from werkzeug.middleware.proxy_fix import ProxyFix
app.wsgi_app = ProxyFix(app.wsgi_app, x_proto=1, x_host=1)
MAX_FOTO = 12 * 1024 * 1024
app.config["MAX_CONTENT_LENGTH"] = MAX_FOTO + 1024 * 1024


# ---------------------------------------------------------------------------
# PÁGINAS
# ---------------------------------------------------------------------------
@app.get("/")
def pagina_inicio():
    return render_template("index.html", tipos=db.TIPOS)


@app.get("/cuadro/<int:cuadro_id>")
def pagina_cuadro(cuadro_id):
    # La ficha a la que enlazan el listado y el agente. Los datos salen de SQLite.
    cuadro = db.obtener_cuadro(cuadro_id)
    if not cuadro:
        return "Este cuadro no está en el archivo", 404
    return render_template("cuadro.html", cuadro=cuadro, material=herramientas.lista_material(cuadro),
                           hay_plano=plano.disponible())


@app.get("/cuadro/<int:cuadro_id>/datos.json")
def datos_cuadro(cuadro_id):
    # Lo que se lleva a otros documentos (presupuesto, pedido, certificado): el cuadro y su lista de material
    cuadro = db.obtener_cuadro(cuadro_id)
    if not cuadro:
        return jsonify({"error": "Este cuadro no está en el archivo"}), 404
    return jsonify({"cuadro": cuadro, "material": herramientas.lista_material(cuadro)})


@app.get("/api/agente/plano.pdf")
def plano_conversacion():
    # El plano del cuadro que se está revisando, antes de guardarlo: lo que el agente tiene en memoria
    memoria = agente.obtener_memoria(str(request.args.get("cid", ""))[:64])
    cuadro = memoria["cuadro"]
    if cuadro is None or memoria["revision"] is None:
        return "Todavía no hay ningún cuadro revisado", 404
    datos = {"obra": memoria["perfil"]["obra"], "tipo": memoria["perfil"]["tipo"], "iga": cuadro["iga"],
             "sin_diferencial": [], "diferenciales": [
                 {"calibre": d["calibre"], "ma": d["ma"],
                  "circuitos": [{"calibre": c["calibre"], "rotulo": c.get("rotulo") or c.get("leido", "")} for c in d["circuitos"]]}
                 for d in cuadro["diferenciales"]]}
    try:
        pdf = plano.generar_pdf(datos)
    except RuntimeError as error:
        log.warning("plano de la conversación: %s", error)
        return str(error), 503
    return Response(pdf, mimetype="application/pdf", headers={"Content-Disposition": "inline; filename=plano.pdf"})


@app.get("/cuadro/<int:cuadro_id>/plano.pdf")
def plano_cuadro(cuadro_id):
    # El plano de verdad: los datos revisados van al motor de planos de la oficina (sin modelo)
    cuadro = db.obtener_cuadro(cuadro_id)
    if not cuadro:
        return "Este cuadro no está en el archivo", 404
    try:
        pdf = plano.generar_pdf(cuadro)
    except RuntimeError as error:
        log.warning("plano del cuadro %s: %s", cuadro_id, error)
        return str(error), 503
    return Response(pdf, mimetype="application/pdf",
                    headers={"Content-Disposition": f"inline; filename=plano_cuadro_{cuadro_id}.pdf"})


@app.get("/cuadro/<int:cuadro_id>/material.csv")
def material_cuadro(cuadro_id):
    cuadro = db.obtener_cuadro(cuadro_id)
    if not cuadro:
        return "Este cuadro no está en el archivo", 404
    salida = io.StringIO()
    escritor = csv.writer(salida, delimiter=";")
    escritor.writerow(["aparato", "calibre", "sensibilidad_mA", "unidades"])
    for fila in herramientas.lista_material(cuadro):
        escritor.writerow([fila["aparato"], fila["calibre"], fila["ma"] or "", fila["unidades"]])
    return Response(salida.getvalue(), mimetype="text/csv; charset=utf-8",
                    headers={"Content-Disposition": f"attachment; filename=material_cuadro_{cuadro_id}.csv"})


# ---------------------------------------------------------------------------
# ARCHIVO: filtros exactos -> SQL
# ---------------------------------------------------------------------------
@app.get("/api/cuadros")
def api_listar():
    return jsonify(db.listar_cuadros(tipo=request.args.get("tipo") or None,
                                     obra=request.args.get("obra") or None))


@app.get("/api/cuadros/<int:cuadro_id>")
def api_obtener(cuadro_id):
    cuadro = db.obtener_cuadro(cuadro_id)
    return jsonify(cuadro) if cuadro else (jsonify({"error": "No existe"}), 404)


@app.delete("/api/cuadros/<int:cuadro_id>")
def api_borrar(cuadro_id):
    db.borrar_cuadro(cuadro_id)          # 1) SQLite
    rag.desindexar_cuadro(cuadro_id)     # 2) Qdrant
    return jsonify({"ok": True})


# ---------------------------------------------------------------------------
# RAG: solo la búsqueda, sin LLM (para ver qué devuelve Qdrant y con qué score)
# ---------------------------------------------------------------------------
@app.get("/api/buscar")
def api_buscar():
    q = request.args.get("q", "").strip()
    if not q:
        return jsonify([])
    return jsonify(rag.buscar_cuadros(q, tipo=request.args.get("tipo") or None, limite=5))


@app.get("/api/rotulo")
def api_rotulo():
    q = request.args.get("q", "").strip()
    if not q:
        return jsonify([])
    return jsonify(rag.buscar_rotulo(q, tipo=request.args.get("tipo") or None, limite=5))


@app.get("/api/normativa")
def api_normativa():
    q = request.args.get("q", "").strip()[:300]
    if not q:
        return jsonify({"respuesta": "", "fuentes": []})
    try:
        return jsonify(herramientas.consultar_normativa(q))
    except Exception:
        log.exception("error en la normativa")
        return jsonify({"respuesta": "No he podido contestar: revisa que Ollama esté arrancado.", "fuentes": []}), 500


# ---------------------------------------------------------------------------
# AGENTE
# ---------------------------------------------------------------------------
# Escritura doble en la misma petición: al guardar, primero SQLite y después
# Qdrant. Es lo más sencillo y el cambio se ve al momento; si Qdrant fallara
# después de guardar en SQLite quedarían desincronizados, y para eso está
# "seed.py --solo-indice", que rehace el índice con lo que hay en SQLite.
@app.post("/api/agente")
def api_agente():
    # El navegador solo manda su ID de conversación y el mensaje nuevo:
    # la memoria la guarda el servidor.
    datos = request.get_json(silent=True) or {}
    if not datos.get("conversacion_id") or not str(datos.get("mensaje", "")).strip():
        return jsonify({"error": "Faltan conversacion_id o mensaje"}), 400
    if len(str(datos["mensaje"])) > 4000:
        return jsonify({"error": "El mensaje es demasiado largo"}), 400
    try:
        respuesta, memoria = agente.preguntar(str(datos["conversacion_id"])[:64], str(datos["mensaje"]), request.host_url)
    except Exception:   # p. ej. Ollama apagado o el modelo sin descargar
        log.exception("error en el agente")
        return jsonify({"respuesta": "No he podido contestar: revisa que Ollama esté arrancado "
                                     "y con los modelos descargados.", "memoria": None}), 500
    return jsonify({"respuesta": respuesta, "memoria": memoria})


@app.errorhandler(413)
def demasiado_grande(_error):
    return jsonify({"error": "La foto pesa demasiado (máximo 12 MB)"}), 413


@app.post("/api/agente/foto")
def api_foto():
    # La foto la lee un modelo y otro revisa cada dato (vision.py); lo que sale es el
    # mismo texto que antes se tecleaba, y entra al agente como un boceto más.
    cid = str(request.form.get("conversacion_id", ""))[:64]
    foto = request.files.get("foto")
    if not cid or foto is None:
        return jsonify({"error": "Faltan conversacion_id o la foto"}), 400
    datos = foto.read(MAX_FOTO + 1)
    if len(datos) > MAX_FOTO:
        return jsonify({"error": "La foto pesa demasiado (máximo 12 MB)"}), 413
    giro = request.form.get("giro", "")
    try:
        lectura = vision.leer_foto(datos, int(giro) if giro in ("0", "90", "180", "270") else None)
    except vision.FotoNoValida:
        return jsonify({"error": "Eso no es una foto que pueda abrir (vale JPG o PNG)"}), 400
    except Exception:
        log.exception("error leyendo la foto")
        return jsonify({"error": "No he podido leer la foto: revisa que LM Studio esté arrancado o que haya internet."}), 500
    aviso = vision.resumen(lectura)
    if not lectura["texto"]:
        return jsonify({"lectura": "", "aviso": aviso, "respuesta": None, "memoria": None})
    try:
        agente.olvidar(cid)                     # una foto es un boceto nuevo
        respuesta, memoria = agente.preguntar(cid, lectura["texto"], request.host_url)
    except Exception:
        log.exception("error en el agente")
        return jsonify({"lectura": lectura["texto"], "aviso": aviso, "memoria": None,
                        "respuesta": "He leído la foto pero no he podido revisarla: ¿está Ollama arrancado?"}), 500
    return jsonify({"lectura": lectura["texto"], "aviso": aviso, "respuesta": respuesta, "memoria": memoria,
                    "lectores": lectura["lectores"], "giro": lectura["giro"]})


@app.post("/api/agente/guardar")
def api_guardar():
    datos = request.get_json(silent=True) or {}
    cid = str(datos.get("conversacion_id", ""))[:64]
    cuadro_id, mensaje = agente.guardar_en_archivo(cid, request.host_url)
    return jsonify({"id": cuadro_id, "mensaje": mensaje, "memoria": agente.resumen_memoria(cid)}), \
        (201 if cuadro_id else 400)


if __name__ == "__main__":
    # El 5000 suele estar reservado en Windows; uso el 8000.
    # Sin el recargador de Flask: arranca dos procesos y Qdrant en modo local
    # solo deja abrir su carpeta a uno.
    app.run(host="127.0.0.1", port=config.PORT, debug=False)
