# -*- coding: utf-8 -*-
"""
Configuración del proyecto.

Lo que cambia de un ordenador a otro se lee del fichero .env (ver .env.example),
así el código es el mismo en todos.
"""
import os

from dotenv import load_dotenv

load_dotenv()

CARPETA = os.path.dirname(os.path.abspath(__file__))

# --- Datos ----------------------------------------------------------------------
# Los cuadros sacados de los 532 planos en PDF (ml/extraer_dataset.py). Con ellos
# se entrenan los modelos de ML y se llena el archivo (seed.py).
PLANOS_JSON = os.getenv("PLANOS_JSON", os.path.join(CARPETA, "datos", "planos.json"))
BASE_CONOCIMIENTO = os.path.join(CARPETA, "base_conocimiento")
MODELO_TIPO = os.path.join(CARPETA, "ml", "modelos", "tipo.joblib")
MODELO_IGA = os.path.join(CARPETA, "ml", "modelos", "iga.joblib")

# --- Base de datos RELACIONAL (SQLite): la fuente de la verdad ------------------
SQLITE_PATH = os.getenv("SQLITE_PATH", os.path.join(CARPETA, "archivo.db"))

# --- Base de datos VECTORIAL (Qdrant): índice derivado, se rehace con seed.py ----
# Sin QDRANT_URL se usa Qdrant en modo local (una carpeta, sin Docker).
# Con QDRANT_URL=http://localhost:6333 se usa el servidor (docker run qdrant/qdrant).
QDRANT_URL = os.getenv("QDRANT_URL", "")
QDRANT_PATH = os.getenv("QDRANT_PATH", os.path.join(CARPETA, "qdrant_local"))

# --- OLLAMA (todo en local) -----------------------------------------------------
OLLAMA_HOST = os.getenv("OLLAMA_HOST", "http://localhost:11434")

# Embedding: bge-m3. En la tarea anterior (archivo inventado, 14 cuadros) ganaba
# nomic-embed-text, pero con el archivo REAL y la normativa en español gana bge-m3
# en las dos cosas: rótulos acierto@1 0,93 frente a 0,78 (comparar_rotulos.py) y
# normativa acierto@3 1,00 frente a 0,92 (comparar_troceo.py). Además separa
# mejor las preguntas sin respuesta. Si se cambia, hay que volver a lanzar seed.py.
EMBEDDING_MODEL = os.getenv("EMBEDDING_MODEL", "bge-m3")

# LLM: Qwen 4 de 35B en LM Studio. El enrutado a herramientas se hace con salida
# estructurada (un JSON Schema con la lista cerrada de herramientas): medido, acierta
# el 100 % frente al 68 % con "tools". gemma3:4b, el modelo ligero, ni admite "tools".
# El modelo de texto del proyecto es Qwen 4 de 35B en LM Studio (gráfica de 16 GB). Con una gráfica de 6 GB:
# LLM_MODEL=gemma3:4b (Ollama), que es con el que están hechos los experimentos de prompting.
LLM_MODEL = os.getenv("LLM_MODEL", "lmstudio:huihui-qwen4-35b-a3b-abliterated")
# Pensar antes de contestar: "" = no se le dice nada (gemma3:4b no sabe), 0 = apagado, 1 = encendido
LLM_PENSAR = {"": None, "0": False, "1": True}[os.getenv("LLM_PENSAR", "")]
# Enrutado a herramientas: "esquema" (salida estructurada con enum) o "tools" (tool calling)
ENRUTADO = os.getenv("ENRUTADO", "esquema")
SEMILLA = int(os.getenv("SEMILLA", "42"))

# --- Umbrales del RAG (medidos, ver docs/decisiones.md) --------------------------
# Rótulos: por encima de UMBRAL_ROTULO y con MARGEN_ROTULO de ventaja sobre el
# segundo, el rótulo leído se cambia por el del archivo sin preguntar.
# Con bge-m3 el punto de menor coste es 0,70 sin margen: 34 bien, 1 mal y 12
# preguntados de 47 (el margen quitaba más cambios buenos que malos).
UMBRAL_ROTULO = float(os.getenv("UMBRAL_ROTULO", "0.70"))
MARGEN_ROTULO = float(os.getenv("MARGEN_ROTULO", "0.0"))
# Normativa: si el fragmento más parecido no llega a esta similitud, el agente
# contesta que no lo tiene en su base en vez de dejar que el LLM se lo invente.
# Con bge-m3 la pregunta buena con menos score sacó 0,53 y tres de las seis
# trampa se quedan por debajo de 0,50. Las otras las para el prompt.
UMBRAL_NORMATIVA = float(os.getenv("UMBRAL_NORMATIVA", "0.50"))
FRAGMENTOS_NORMATIVA = 3

# Troceo de la base de conocimiento: "secciones" (elegido), "fijo" o "documento".
TROCEO = os.getenv("TROCEO", "secciones")

# Lectura de la foto del boceto (vision.py): un lector local y un revisor (Gemini Decisions)
VISION_LOCAL = os.getenv("VISION_LOCAL", "1") == "1"            # modelo con visión en LM Studio
VISION_LOCAL_URL = os.getenv("VISION_LOCAL_URL", "http://localhost:1234/v1")
VISION_LOCAL_MODEL = os.getenv("VISION_LOCAL_MODEL", "huihui-qwen4-35b-a3b-abliterated")
VISION_LOCAL_ESPERA = int(os.getenv("VISION_LOCAL_ESPERA", "300"))
# 1: en los calibres vale el lector local aunque la nube lea otra cosa (menos dudas);
# 0: cualquier desacuerdo es duda. Las sensibilidades y el IGA siempre necesitan a los dos.
VISION_MANDA_LOCAL = os.getenv("VISION_MANDA_LOCAL", "1") == "1"
VISION_NUBE = os.getenv("VISION_NUBE", "1") == "1"              # con 0 la foto no sale del ordenador
VISION_NUBE_MODEL = os.getenv("VISION_NUBE_MODEL", "gemini-flash-lite-latest")
VISION_NUBE_ESPERA = int(os.getenv("VISION_NUBE_ESPERA", "60"))
GEMINI_API_KEY = os.getenv("GEMINI_API_KEY", "")                # solo en .env, nunca en el código
FOTOS_PRUEBA = os.getenv("FOTOS_PRUEBA", "")                    # carpeta con bocetos reales y su plano (no se sube)

PORT = int(os.getenv("PORT", "8000"))

# El motor de planos de la oficina (otro proyecto). Si no está, la app no ofrece el plano.
PLANOS_DIR = os.path.expanduser(os.getenv("PLANOS_DIR", "~/proyectos/planos"))
# El cajetín del motor lleva la empresa, el logotipo y la firma de la oficina: por defecto salen en blanco
PLANO_CAJETIN_ORIGINAL = os.getenv("PLANO_CAJETIN_ORIGINAL", "0") == "1"
PLANO_EMPRESA = os.getenv("PLANO_EMPRESA", "OFICINA TÉCNICA (DEMO)")
PLANO_MARCA = os.getenv("PLANO_MARCA", "BOCETOS A LIMPIO")
PLANO_MARCA_PIE = os.getenv("PLANO_MARCA_PIE", "del boceto al plano")
PLANO_AUTOR = os.getenv("PLANO_AUTOR", "DANIEL ALARCÓN")
PLANO_AUTOR_PIE = os.getenv("PLANO_AUTOR_PIE", "MÁSTER DE IA · 2026")

# El revisor: Gemini Decisions, un modelo de decisión (no genera texto: elige entre opciones
# y da una probabilidad calibrada). Mira la foto y confirma un dato solo si está muy seguro.
# (En el montaje anterior hacía de juez de las dudas: de ahí el nombre de las variables.)
# con 0 (por defecto) lee solo el modelo local y el modelo de decisión revisa cada dato; con 1, dos lectores y juez
VISION_SEGUNDO_LECTOR = os.getenv("VISION_SEGUNDO_LECTOR", "0") == "1"
VISION_JUEZ = os.getenv("VISION_JUEZ", "1") == "1"
VISION_JUEZ_MODEL = os.getenv("VISION_JUEZ_MODEL", "gemini-decision-2")
VISION_JUEZ_UMBRAL = float(os.getenv("VISION_JUEZ_UMBRAL", "0.9"))
