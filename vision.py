# -*- coding: utf-8 -*-
"""
=============================================================================
 LEER LA FOTO DEL BOCETO: dos lectores y una comparación
=============================================================================
 El técnico no tiene tiempo de teclear el boceto. Aquí la foto la leen DOS
 modelos por separado y el código compara lo que han sacado:

   - lector local : un modelo con visión en LM Studio (Qwen 4 de 35B), en la gráfica
   - lector nube  : Gemini Flash Lite (rápido y gratis para probar)

 Donde los dos coinciden, el dato se da por bueno. Donde no coinciden, el dato
 se marca con "?" y pasa a ser una DUDA: el agente la resuelve como cualquier
 otra (mira el archivo, estima con el ML y, si no, pregunta al técnico).

 Ningún modelo decide: la comparación es código. Y lo que sale de aquí es el
 mismo texto que antes se tecleaba (IGA / DIF / circuitos), así que el resto
 del agente no cambia.

 Si un lector no está (sin internet, LM Studio apagado), se sigue con el otro
 y se dice. La foto solo sale del ordenador si VISION_NUBE está activada.
=============================================================================
"""
import base64
import difflib
import http.client
import io
import json
import logging
import re
import threading
import time
import unicodedata
import urllib.error
import urllib.parse
import urllib.request
from PIL import Image, ImageOps

import config

log = logging.getLogger("vision")

PROMPT = """Esta es la foto de un boceto a mano de un cuadro eléctrico (esquema unifilar), en español.
Pásalo a texto con ESTE formato exacto, sin explicar nada:

Cuadro: <título del cuadro, si está escrito>
IGA: 4x40 A
DIF 2x40 A 30 mA
- 2x10 A Alumbrado escalera
- 2x16 A Enchufes
DIF 4x25 A 300 mA
- 4x16 A Grupo presión

Reglas:
- IGA es el interruptor general: el primero, del que cuelga todo.
- Cada diferencial (DIF) lleva su sensibilidad en mA (30, 300 o 500). Debajo, con guion, los circuitos que cuelgan de él.
- Cada circuito: polos x amperios y su rótulo, tal como está escrito.
- Copia solo lo que se ve. No inventes ni completes.
- Si un número no se distingue, pon el que más se parezca seguido de ? (por ejemplo 300? mA, 2x16? A).
"""

LADO_MINIMO = 1600      # las fotos pequeñas se amplían: la letra a mano pequeña no se lee
LADO_MAXIMO = 2400
PIXELES_MAXIMOS = 40_000_000    # una foto de móvil tiene 12-50 MP; más que esto no es una foto
UN_LOCAL_A_LA_VEZ = threading.Lock()   # LM Studio reparte el contexto si le llegan dos imágenes a la vez


class FotoNoValida(ValueError):
    """La foto no se puede abrir o no es una imagen."""


# ---------------------------------------------------------------------------
# 1. PREPARAR LA IMAGEN
# ---------------------------------------------------------------------------
def abrir(datos: bytes) -> Image.Image:
    try:
        imagen = Image.open(io.BytesIO(datos), formats=("JPEG", "PNG", "WEBP"))
        if imagen.width * imagen.height > PIXELES_MAXIMOS:
            raise FotoNoValida("La foto es demasiado grande")
        imagen = ImageOps.exif_transpose(imagen).convert("RGB")   # el móvil guarda el giro aparte
        lado = max(imagen.size)
        if lado < LADO_MINIMO or lado > LADO_MAXIMO:
            factor = (LADO_MINIMO if lado < LADO_MINIMO else LADO_MAXIMO) / lado
            imagen = imagen.resize((max(1, round(imagen.width * factor)), max(1, round(imagen.height * factor))),
                                   Image.LANCZOS)
    except FotoNoValida:
        raise
    except Exception as error:
        raise FotoNoValida("No he podido abrir la foto") from error
    return imagen


def a_base64(imagen: Image.Image, giro: int = 0) -> str:
    if giro:
        imagen = imagen.rotate(giro, expand=True)
    memoria = io.BytesIO()
    imagen.save(memoria, "JPEG", quality=90)
    return base64.b64encode(memoria.getvalue()).decode()


# ---------------------------------------------------------------------------
# 2. LOS DOS LECTORES
# ---------------------------------------------------------------------------
def _post(url: str, cuerpo: dict, cabeceras: dict, espera: int) -> dict:
    peticion = urllib.request.Request(url, json.dumps(cuerpo).encode(),
                                      {"Content-Type": "application/json", **cabeceras})
    with urllib.request.urlopen(peticion, timeout=espera) as respuesta:
        return json.load(respuesta)


def leer_local(foto_b64: str, rapido: bool = False) -> str:
    """Modelo con visión en LM Studio (API tipo OpenAI).
    Pensando lee mejor la letra, pero tarda (y a veces gasta toda la respuesta
    en pensar). Por eso hay dos pases:
      - rápido: sin pensar nada (reasoning_effort none), unos 3 segundos
      - con cuidado: pensando, pero poco ("/no_think" en este modelo no lo apaga
        del todo: lo acorta, que es justo lo que mejor leyó en las pruebas)"""
    cuerpo = {"model": config.VISION_LOCAL_MODEL, "temperature": 0,
              "max_tokens": 1200 if rapido else 3000,
              "messages": [{"role": "user", "content": [
                  {"type": "text", "text": PROMPT + ("" if rapido else " /no_think")},
                  {"type": "image_url", "image_url": {"url": "data:image/jpeg;base64," + foto_b64}}]}]}
    if rapido:
        cuerpo["reasoning_effort"] = "none"
    with UN_LOCAL_A_LA_VEZ:
        datos = _post(config.VISION_LOCAL_URL.rstrip("/") + "/chat/completions", cuerpo, {}, config.VISION_LOCAL_ESPERA)
    # el razonamiento no es lectura: fuera, también si se quedó a medias sin cerrar
    return re.sub(r"<think>.*?(?:</think>|$)", "", datos["choices"][0]["message"].get("content") or "", flags=re.S)


def leer_local_rapido(foto_b64: str) -> str:
    return leer_local(foto_b64, rapido=True)


def leer_nube(foto_b64: str) -> str:
    """Gemini. La clave va en la cabecera, nunca en la dirección."""
    if not nube_activa():                              # con VISION_NUBE=0 la foto no sale, la llame quien la llame
        raise RuntimeError("La lectura en la nube está desactivada")
    modelo = urllib.parse.quote(config.VISION_NUBE_MODEL, safe="")
    url = f"https://generativelanguage.googleapis.com/v1beta/models/{modelo}:generateContent"
    cuerpo = {"contents": [{"parts": [{"inline_data": {"mime_type": "image/jpeg", "data": foto_b64}},
                                      {"text": PROMPT}]}],
              "generationConfig": {"temperature": 0}}
    for intento in range(3):
        try:
            datos = _post(url, cuerpo, {"x-goog-api-key": config.GEMINI_API_KEY.strip()}, config.VISION_NUBE_ESPERA)
            break
        except urllib.error.HTTPError as error:
            # 429: tope por minuto de la clave gratuita; 500/503: el servicio va cargado. Pasa a ratos: se reintenta
            if error.code not in (429, 500, 503) or intento == 2:
                raise
            time.sleep(4 * (intento + 1))
    partes = (datos.get("candidates") or [{}])[0].get("content", {}).get("parts", [])
    return "".join(parte.get("text", "") for parte in partes)


def nube_activa() -> bool:
    return config.VISION_NUBE and bool(config.GEMINI_API_KEY.strip())


# ---------------------------------------------------------------------------
# 3. DEL TEXTO DEL MODELO AL FORMATO DEL AGENTE
# ---------------------------------------------------------------------------
RE_CAL = re.compile(r"(\d)\s*[xX×]\s*(\d{1,3})\s*(\?)?\s*(?:A(?![\w]))?\s*(\?)?")
RE_MA = re.compile(r"(\d{2,3})\s*(\?)?\s*m\s*A\s*(\?)?", re.I)


def limpiar(texto: str) -> str:
    """Deja cada línea como la espera agente.leer_boceto (los modelos escriben
    '2x10A', '* 2x10 A ...', 'Dif.', bloques de código...)."""
    lineas = []
    for linea in texto.replace("```", "").splitlines():
        linea = linea.strip().lstrip("*•·").strip()
        if not linea:
            continue
        if re.match(r"^(cuadro|obra)\s*:", linea, re.I):
            lineas.append(linea)
            continue
        calibre = RE_CAL.search(linea)
        if not calibre and re.match(r"^DIF", linea, re.I):
            # un diferencial sin calibre legible no se puede perder (sus circuitos colgarían
            # del anterior): se deja con un calibre de relleno y "?" para que se pregunte
            ma = RE_MA.search(linea)
            lineas.append(f"DIF 2x40? A {ma.group(1) if ma else '30'}? mA")
            continue
        if not calibre:
            continue                                   # texto suelto: no es un dato del cuadro
        cal = f"{calibre.group(1)}x{calibre.group(2)}{'?' if calibre.group(3) or calibre.group(4) else ''} A"
        resto = (linea[:calibre.start()] + " " + linea[calibre.end():]).strip()
        if re.match(r"^IGA\b", linea, re.I):
            lineas.append(f"IGA: {cal}")
        elif re.match(r"^DIF", linea, re.I):
            ma = RE_MA.search(resto)
            # sin sensibilidad legible: 30 con "?" -> es una duda y el agente la pregunta
            lineas.append(f"DIF {cal} {ma.group(1) + ('?' if ma.group(2) or ma.group(3) else '') if ma else '30?'} mA")
        else:
            rotulo = re.sub(r"^[-–—:\s]+", "", RE_MA.sub("", resto)).strip() or "?"
            lineas.append(f"- {cal} {rotulo}")
    return "\n".join(lineas)


def _clave(texto: str) -> str:
    sin = unicodedata.normalize("NFD", texto.lower())
    return "".join(c for c in sin if c.isalnum() or c == " ").strip()


def parecido(a: str, b: str) -> float:
    return difflib.SequenceMatcher(None, _clave(a), _clave(b)).ratio()


# ---------------------------------------------------------------------------
# 4. COMPARAR LAS DOS LECTURAS (código, no modelo)
# ---------------------------------------------------------------------------
def _valor(a, b, notas, que, dudan_los_dos=False, manda_a=False):
    """Devuelve (valor, dudoso). Firme solo si los dos leen lo mismo y al menos uno lo ve claro:
    si no coinciden manda el primero y queda como duda; si coinciden pero los dos dudan, también.
    Con manda_a (calibres, cuando el lector a es el de referencia) el desacuerdo no es duda:
    vale lo de a y queda apuntado. Solo si a lo veía claro."""
    if a != b:
        if manda_a:
            notas.append(f"{que}: me quedo con {a} (el otro lector lee {b})")
            return a, False
        notas.append(f"{que}: uno lee {a} y el otro {b}")
        return a, True
    if dudan_los_dos:
        notas.append(f"{que}: ninguno de los dos lo ve claro")
        return a, True
    return a, False


def _dudas(cuadro: dict) -> set:
    return {(d["campo"], d.get("dif"), d.get("circ")) for d in cuadro.get("dudas", [])}


def _emparejar(circuitos_a: list, circuitos_b: list) -> list:
    """Parejas (a, b) de circuitos que son el mismo: primero por rótulo parecido, luego por posición."""
    libres = list(range(len(circuitos_b)))
    parejas = []
    for i, a in enumerate(circuitos_a):
        mejor = max(libres, key=lambda j: parecido(a["leido"], circuitos_b[j]["leido"]), default=None)
        igual = parecido(a["leido"], circuitos_b[mejor]["leido"]) if mejor is not None else 0
        # por posición solo si además el rótulo se parece algo: dos circuitos distintos no se comparan
        if igual >= 0.6 or (igual >= 0.5 and len(circuitos_a) == len(circuitos_b) and mejor == i):
            libres.remove(mejor)
            parejas.append((a, circuitos_b[mejor]))
        else:
            parejas.append((a, None))
    return parejas + [(None, circuitos_b[j]) for j in libres]


def _en_comun(da: dict, db: dict) -> float:
    """Cuánto se parecen dos diferenciales: los circuitos que comparten y, de desempate, sus valores."""
    rotulos = sum(1 for x, y in _emparejar(da["circuitos"], db["circuitos"]) if x and y
                  and parecido(x["leido"], y["leido"]) >= 0.6)
    return rotulos + 0.3 * (da["calibre"] == db["calibre"]) + 0.3 * (da["ma"] == db["ma"])


def _emparejar_diferenciales(difs_a: list, difs_b: list) -> list:
    """Cada lector agrupa los circuitos a su manera y no siempre en el mismo orden:
    los diferenciales se emparejan por los circuitos que tienen debajo, no por su posición."""
    libres, parejas = list(range(len(difs_b))), []
    for da in difs_a:
        mejor = max(libres, key=lambda j: _en_comun(da, difs_b[j]), default=None)
        if mejor is not None and _en_comun(da, difs_b[mejor]) > 0:
            libres.remove(mejor)
            parejas.append((da, difs_b[mejor]))
        else:
            parejas.append((da, None))
    return parejas + [(None, difs_b[j]) for j in libres]


def _circuitos(grupo_a: list, grupo_b: list, donde: str, notas: list, cuenta: dict,
               dudas_a: set = frozenset(), dudas_b: set = frozenset(), manda_a: bool = False,
               todos_a: tuple = ()) -> list:
    """dudas_a / dudas_b: posiciones (dentro de su grupo) de los circuitos cuyo calibre marcó con "?" cada lector."""
    lineas = []
    for a, b in _emparejar(grupo_a, grupo_b):
        uno = a or b
        cuenta["datos"] += 1
        duda_de_a = a is not None and any(x is a for k, x in enumerate(grupo_a) if k in dudas_a)
        if a is None and any(parecido(b["leido"], otro) >= 0.8 for otro in todos_a):
            # el otro lector ya tiene ese circuito, colgado de otro diferencial: no se repite
            notas.append(f"«{b['leido']}»: los lectores lo cuelgan de diferenciales distintos")
            cuenta["datos"] -= 1
            continue
        if a is None or b is None:
            if manda_a and a is not None and not duda_de_a:   # lo ve el lector de referencia y lo ve claro
                notas.append(f"«{a['leido']}» ({donde}): solo lo ve el lector de referencia; lo dejo")
                cuenta["iguales"] += 1
                lineas.append(f"- {a['calibre']} {a['leido']}")
                continue
            notas.append(f"«{uno['leido']}» ({donde}): solo lo ve uno de los dos")
            lineas.append(f"- {uno['calibre'].replace(' A', '? A')} {uno['leido']}")
            continue
        los_dos = duda_de_a and any(x is b for k, x in enumerate(grupo_b) if k in dudas_b)
        calibre, dudoso = _valor(a["calibre"], b["calibre"], notas, f"calibre de «{a['leido']}»", los_dos,
                                 manda_a and not duda_de_a)
        cuenta["iguales"] += not dudoso
        if parecido(a["leido"], b["leido"]) < 0.8:
            notas.append(f"rótulo: uno lee «{a['leido']}» y el otro «{b['leido']}»")
        lineas.append(f"- {calibre.replace(' A', '? A') if dudoso else calibre} {a['leido']}")
    return lineas


def comparar(a: dict | None, b: dict | None, manda_a: bool = False) -> tuple[str, dict]:
    """Junta dos lecturas (ya como cuadros de agente.leer_boceto) en un texto.
    Lo que no coincide lleva "?". Devuelve (texto, {datos, iguales, notas}).

    manda_a: en los CALIBRES (circuitos y diferenciales) vale lo que lee a cuando
    lo ve claro, aunque b lea otra cosa. Lo delicado no cambia: la sensibilidad
    de un diferencial (30 o 300 mA es la diferencia entre proteger o no a una
    persona) y el interruptor general siguen necesitando que coincidan los dos."""
    notas, cuenta, lineas = [], {"datos": 0, "iguales": 0}, []
    if a is None or b is None:
        raise ValueError("comparar necesita las dos lecturas")
    dudas_a, dudas_b = _dudas(a), _dudas(b)
    todos_a = tuple(c["leido"] for c in a["sin_diferencial"] + [c for d in a["diferenciales"] for c in d["circuitos"]])
    if a.get("tipo") or b.get("tipo"):
        lineas.append(f"Cuadro: {a.get('tipo') or b.get('tipo')}")
    if a["iga"] or b["iga"]:
        cuenta["datos"] += 1
        if a["iga"] and b["iga"]:
            iga, dudoso = _valor(a["iga"], b["iga"], notas, "interruptor general",
                                 ("iga", None, None) in dudas_a and ("iga", None, None) in dudas_b)
        else:
            iga, dudoso = a["iga"] or b["iga"], True
            notas.append("interruptor general: solo lo ve uno de los dos")
        cuenta["iguales"] += not dudoso
        lineas.append(f"IGA: {iga.replace(' A', '? A') if dudoso else iga}")
    lineas += _circuitos(a["sin_diferencial"], b["sin_diferencial"], "sin diferencial", notas, cuenta,
                         manda_a=manda_a, todos_a=todos_a)
    for n, (da, db) in enumerate(_emparejar_diferenciales(a["diferenciales"], b["diferenciales"])):
        uno = da or db
        cuenta["datos"] += 2
        if da is None or db is None:
            suyos = _circuitos(da["circuitos"] if da else [], db["circuitos"] if db else [],
                               f"diferencial {n + 1}", notas, cuenta, manda_a=manda_a, todos_a=todos_a)
            if da is None and db["circuitos"] and not suyos:
                cuenta["datos"] -= 2          # todos sus circuitos ya están en otro diferencial: es otra forma de agrupar
                continue
            notas.append(f"diferencial {n + 1}: solo lo ve uno de los dos")
            lineas.append(f"DIF {uno['calibre'].replace(' A', '? A')} {uno['ma']}? mA")
            lineas += suyos
            continue
        ia, ib = a["diferenciales"].index(da), b["diferenciales"].index(db)
        calibre, duda_c = _valor(da["calibre"], db["calibre"], notas, f"calibre del diferencial {n + 1}",
                                 ("dif_calibre", ia, None) in dudas_a and ("dif_calibre", ib, None) in dudas_b,
                                 manda_a and ("dif_calibre", ia, None) not in dudas_a)
        ma, duda_m = _valor(da["ma"], db["ma"], notas, f"sensibilidad del diferencial {n + 1} (mA)",
                            ("ma", ia, None) in dudas_a and ("ma", ib, None) in dudas_b)
        cuenta["iguales"] += (not duda_c) + (not duda_m)
        lineas.append(f"DIF {calibre.replace(' A', '? A') if duda_c else calibre} {ma}{'?' if duda_m else ''} mA")
        lineas += _circuitos(da["circuitos"], db["circuitos"], f"diferencial {n + 1}", notas, cuenta,
                             {k for campo, d, k in dudas_a if campo == "calibre" and d == ia},
                             {k for campo, d, k in dudas_b if campo == "calibre" and d == ib}, manda_a, todos_a)
    return "\n".join(lineas), {**cuenta, "notas": notas}


# ---------------------------------------------------------------------------
# 5. EL GIRO DE LA HOJA
# ---------------------------------------------------------------------------
def _datos(cuadro: dict | None) -> int:
    if not cuadro:
        return 0
    return (bool(cuadro["iga"]) + len(cuadro["sin_diferencial"])
            + sum(1 + len(d["circuitos"]) for d in cuadro["diferenciales"]))


FALLOS: list = []       # lectores que no han contestado en la última foto (para decirlo bien)


def _leer_como_cuadro(lector, imagen, giro):
    import agente                     # aquí dentro: agente no depende de este módulo
    try:
        texto = limpiar(lector(a_base64(imagen, giro)))
    except (OSError, http.client.HTTPException, RuntimeError, LookupError, TypeError, ValueError) as error:
        # OSError cubre red caída, tiempo agotado y errores HTTP (401 clave mala, 429 cupo...)
        log.warning("lector %s no disponible: %s %s", lector.__name__, type(error).__name__, getattr(error, "code", ""))
        FALLOS.append(lector.__name__)
        return None, ""
    return agente.leer_boceto(texto), texto


def _coinciden(a: dict | None, b: dict | None) -> int:
    """Cuántos calibres y sensibilidades tienen en común dos lecturas (sin mirar el orden)."""
    def valores(cuadro):
        if not cuadro:
            return []
        circuitos = cuadro["sin_diferencial"] + [c for d in cuadro["diferenciales"] for c in d["circuitos"]]
        return ([cuadro["iga"]] if cuadro["iga"] else []) + [c["calibre"] for c in circuitos] \
            + [x for d in cuadro["diferenciales"] for x in (d["calibre"], d["ma"])]
    resto, n = valores(b), 0
    for valor in valores(a):
        if valor in resto:
            resto.remove(valor)
            n += 1
    return n


def elegir_giro(imagen: Image.Image, referencia: dict | None) -> tuple[int, dict | None]:
    """La hoja llega girada de cualquier manera. Medido: al lector de la nube le da
    igual el giro, pero al local no. El local hace un pase rápido de los cuatro
    giros a la vez y se queda con el que más se parece a la lectura de la nube
    (sin nube, con el que saca más datos)."""
    # de uno en uno: en paralelo LM Studio reparte el contexto y la imagen no cabe
    lecturas = []
    for g in (0, 90, 180, 270):
        lecturas.append((g, _leer_como_cuadro(leer_local_rapido, imagen, g)[0]))
        if "leer_local_rapido" in FALLOS:              # LM Studio no contesta: no insistir tres veces más
            break
    return max(lecturas, key=lambda x: (_coinciden(x[1], referencia), _datos(x[1])))


# ---------------------------------------------------------------------------
# 6. TODO JUNTO
# ---------------------------------------------------------------------------
def leer_foto(datos: bytes, giro: int | None = None) -> dict:
    """De la foto al texto que entiende el agente.
    Devuelve {texto, lectores, giro, datos, iguales, notas}; texto vacío si nadie lee nada."""
    imagen = abrir(datos)
    FALLOS.clear()
    nube = _leer_como_cuadro(leer_nube, imagen, giro or 0)[0] if nube_activa() else None
    local = None
    if config.VISION_LOCAL:
        if giro is None:
            giro, rapido = elegir_giro(imagen, nube)   # el pase rápido de ese giro ya está hecho
        else:
            rapido = _leer_como_cuadro(leer_local_rapido, imagen, giro)[0]
        if "leer_local_rapido" in FALLOS:
            local = None
        elif nube and rapido and not comparar(nube, rapido)[1]["notas"]:
            local = rapido                # ya coinciden en todo: no hace falta mirarlo más despacio
        else:                             # hay diferencias: el local lo mira con cuidado
            local = _leer_como_cuadro(leer_local, imagen, giro)[0] or rapido
    giro = giro or 0
    lectores = [nombre for nombre, cuadro in (("nube", nube), ("local", local)) if cuadro]
    resultado = {"lectores": lectores, "giro": giro, "datos": 0, "iguales": 0, "notas": [], "texto": "",
                 "sin_servicio": not lectores and bool(FALLOS)}
    if nube and local:
        # el local es el lector de referencia: en la medición leyó mejor (36 de 37 calibres, ninguno falso)
        texto, cuenta = comparar(local, nube, manda_a=config.VISION_MANDA_LOCAL)
        resultado.update(texto=texto, **cuenta)
    elif nube or local:
        solo = nube or local
        resultado["texto"] = cuadro_a_texto(solo)
        resultado["datos"] = _datos(solo)
        resultado["notas"] = ["Solo ha leído un modelo: no hay con quién comparar"]
    return resultado


def cuadro_a_texto(cuadro: dict) -> str:
    """Un cuadro de agente.leer_boceto otra vez como texto (conservando sus dudas)."""
    dudas = {(d["campo"], d.get("dif"), d.get("circ")) for d in cuadro.get("dudas", [])}

    def cal(valor, dudoso):
        return valor.replace(" A", "? A") if dudoso else valor

    lineas = [f"Cuadro: {cuadro['tipo']}"] if cuadro.get("tipo") else []
    if cuadro["iga"]:
        lineas.append(f"IGA: {cal(cuadro['iga'], ('iga', None, None) in dudas)}")
    lineas += [f"- {c['calibre']} {c['leido']}" for c in cuadro["sin_diferencial"]]
    for n, dif in enumerate(cuadro["diferenciales"]):
        lineas.append(f"DIF {cal(dif['calibre'], ('dif_calibre', n, None) in dudas)} "
                      f"{dif['ma']}{'?' if ('ma', n, None) in dudas else ''} mA")
        lineas += [f"- {cal(c['calibre'], ('calibre', n, k) in dudas)} {c['leido']}"
                   for k, c in enumerate(dif["circuitos"])]
    return "\n".join(lineas)


def resumen(resultado: dict) -> str:
    """Una frase para el técnico con lo que ha pasado al leer la foto."""
    if resultado.get("sin_servicio"):
        return ("No he podido leer la foto porque no contesta ningún modelo: revisa que LM Studio esté "
                "arrancado y que haya internet. Mientras, puedes pegar la lectura en texto.")
    if not resultado["texto"]:
        return "No he podido leer la foto. Prueba con otra más nítida y derecha, o pega la lectura en texto."
    if len(resultado["lectores"]) < 2:
        quien = "el modelo de la nube" if resultado["lectores"] == ["nube"] else "el modelo local"
        return f"La foto la ha leído solo {quien} ({resultado['datos']} datos): revísala con más cuidado."
    frase = (f"La foto la han leído dos modelos por separado: coinciden en {resultado['iguales']} "
             f"de {resultado['datos']} datos.")
    if resultado["notas"]:
        frase += " Donde no coinciden lo trato como duda:\n" + "\n".join(f"- {n}" for n in resultado["notas"][:8])
        if len(resultado["notas"]) > 8:
            frase += f"\n- … y {len(resultado['notas']) - 8} más"
    return frase
