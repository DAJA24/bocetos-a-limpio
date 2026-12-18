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
import copy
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


def _comunes(da: dict, db: dict) -> int:
    """Circuitos que dos diferenciales comparten (mismo rótulo, o casi)."""
    return sum(1 for x, y in _emparejar(da["circuitos"], db["circuitos"]) if x and y)


def _emparejar_diferenciales(difs_a: list, difs_b: list) -> list:
    """Parejas (ia, ib) de posiciones; None donde un lector no tiene ese diferencial.
    Cada lector agrupa los circuitos a su manera y no siempre en el mismo orden: dos
    diferenciales son el mismo si comparten al menos un circuito (o si los dos están
    vacíos y tienen el mismo calibre). Que coincidan en «30 mA» no basta. Se reparten
    empezando por las parejas que más comparten, no por orden de aparición."""
    candidatas = []
    for i, da in enumerate(difs_a):
        for j, db in enumerate(difs_b):
            comunes = _comunes(da, db)
            vacios = not da["circuitos"] and not db["circuitos"] and da["calibre"] == db["calibre"]
            if comunes or vacios:
                puntos = comunes + 0.3 * (da["calibre"] == db["calibre"]) + 0.3 * (da["ma"] == db["ma"])
                candidatas.append((puntos, -abs(i - j), i, j))
    pareja, usados_b = {}, set()
    for _, _, i, j in sorted(candidatas, reverse=True):
        if i not in pareja and j not in usados_b:
            pareja[i] = j
            usados_b.add(j)
    return ([(i, pareja.get(i)) for i in range(len(difs_a))]
            + [(None, j) for j in range(len(difs_b)) if j not in usados_b])


def _circuitos(grupo_a: list, grupo_b: list, donde: str, notas: list, cuenta: dict,
               dudas_a: set = frozenset(), dudas_b: set = frozenset(), manda_a: bool = False,
               movidos: dict | None = None, saltar: set = frozenset()) -> list:
    """dudas_a / dudas_b: posiciones (dentro de su grupo) de los circuitos cuyo calibre marcó con "?" cada lector.
    movidos: circuitos de a que b también ve, pero colgados de otro diferencial ({id(a): circuito de b}).
    saltar: los de b que ya se han contado así (para no repetirlos)."""
    movidos = movidos or {}
    lineas = []
    for a, b in _emparejar(grupo_a, [x for x in grupo_b if id(x) not in saltar]):
        cuenta["datos"] += 1
        duda_de_a = a is not None and any(x is a for k, x in enumerate(grupo_a) if k in dudas_a)
        duda_de_b = b is not None and any(x is b for k, x in enumerate(grupo_b) if k in dudas_b)
        if a is not None and b is None and id(a) in movidos:
            b = movidos[id(a)]
            notas.insert(0, f"«{a['leido']}»: los dos lo ven, pero cada uno lo cuelga de un diferencial distinto")
        if a is None or b is None:
            # un circuito que solo ve un lector nunca es firme, sea cual sea: puede ser inventado
            uno = a or b
            notas.append(f"«{uno['leido']}» ({donde}): solo lo ve uno de los dos")
            lineas.append(f"- {uno['calibre'].replace('? A', ' A').replace(' A', '? A')} {uno['leido']}")
            continue
        igual = a["calibre"] == b["calibre"]
        calibre, dudoso = _valor(a["calibre"], b["calibre"], notas, f"calibre de «{a['leido']}»",
                                 duda_de_a and duda_de_b, manda_a and not duda_de_a)
        if not dudoso:
            cuenta["iguales" if igual else "local"] += 1
        if parecido(a["leido"], b["leido"]) < 0.8:
            notas.append(f"rótulo: uno lee «{a['leido']}» y el otro «{b['leido']}»")
        lineas.append(f"- {calibre.replace(' A', '? A') if dudoso else calibre} {a['leido']}")
    return lineas


def _prestar_rotulos(a: dict, b: dict, notas: list) -> dict:
    """Un lector a veces lee bien el aparato pero no su rótulo («- 2x10 A» a secas).
    Esa línea no se entiende como circuito, su diferencial se queda vacío y saldría
    repetido. Si en el otro lector hay UN solo sitio donde encaja (un diferencial
    igual, con un circuito de ese calibre que a este le falta), el circuito toma ese
    rótulo; se avisa, porque el rótulo solo lo ha leído uno. Devuelve una copia de a."""
    a = copy.deepcopy(a)
    for linea in list(a.get("no_entendidas", [])):
        suelto = re.fullmatch(r"-\s*(\d+x\d+)\s*A\s*", linea)
        if not suelto:
            continue
        calibre = suelto.group(1) + " A"
        sitios = [(da, c) for da in a["diferenciales"] for db in b["diferenciales"]
                  if (db["calibre"], db["ma"]) == (da["calibre"], da["ma"]) and len(db["circuitos"]) > len(da["circuitos"])
                  for c in db["circuitos"]
                  if c["calibre"] == calibre and not any(parecido(c["leido"], x["leido"]) >= 0.8 for x in da["circuitos"])]
        if len(sitios) != 1:
            continue                               # ninguno o varios: no se adivina
        da, c = sitios[0]
        da["circuitos"].append({**c, "calibre": calibre})
        a["no_entendidas"].remove(linea)
        notas.append(f"rótulo «{c['leido']}»: solo lo lee uno de los dos")
    return a


def _todos(cuadro: dict) -> list:
    """Todos los circuitos de un cuadro, con la sensibilidad del diferencial del que cuelgan."""
    return [(c, None) for c in cuadro["sin_diferencial"]] + \
           [(c, d["ma"]) for d in cuadro["diferenciales"] for c in d["circuitos"]]


def comparar(a: dict | None, b: dict | None, manda_a: bool = False) -> tuple[str, dict]:
    """Junta dos lecturas (ya como cuadros de agente.leer_boceto) en un texto.
    Lo que no coincide lleva "?". Devuelve (texto, {datos, iguales, local, notas}):
    iguales = datos en los que coinciden; local = desacuerdos resueltos a favor de a.

    manda_a: en los CALIBRES de un circuito o diferencial que ven los dos, vale lo
    que lee a cuando lo ve claro, aunque b lea otra cosa. Lo delicado no cambia: la
    sensibilidad de un diferencial (30 o 300 mA es la diferencia entre proteger o no
    a una persona) y el interruptor general siguen necesitando que coincidan los dos,
    y lo que solo ve un lector es siempre duda."""
    notas, cuenta, lineas = [], {"datos": 0, "iguales": 0, "local": 0}, []
    if a is None or b is None:
        raise ValueError("comparar necesita las dos lecturas")
    dudas_a, dudas_b = _dudas(a), _dudas(b)
    a = _prestar_rotulos(a, b, notas)
    b = _prestar_rotulos(b, a, notas)
    parejas = _emparejar_diferenciales(a["diferenciales"], b["diferenciales"])

    # Circuitos que ven los dos pero bajo diferenciales distintos: se casan uno a uno
    # (solo entre los que se han quedado sin pareja en su grupo) para no repetirlos ni perderlos.
    grupos = [(a["sin_diferencial"], b["sin_diferencial"])] + \
             [(a["diferenciales"][i]["circuitos"], b["diferenciales"][j]["circuitos"])
              for i, j in parejas if i is not None and j is not None]
    casados = {id(x) for ga, gb in grupos for par in _emparejar(ga, gb) if par[0] and par[1] for x in par}
    sueltos_a = [c for c, _ in _todos(a) if id(c) not in casados]
    ma_en_b = {id(c): ma for c, ma in _todos(b)}
    movidos, saltar = {}, set()
    for cb, _ in _todos(b):
        if id(cb) in casados or not _clave(cb["leido"]):
            continue
        mejor = max(sueltos_a, key=lambda ca: parecido(ca["leido"], cb["leido"]), default=None)
        if mejor is not None and parecido(mejor["leido"], cb["leido"]) >= 0.8:
            sueltos_a.remove(mejor)
            movidos[id(mejor)] = cb
            saltar.add(id(cb))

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

    def dudas_de(dudas, n):          # posiciones con "?" en el calibre, dentro del diferencial n (-1: sin diferencial)
        return {k for campo, d, k in dudas if campo == "calibre" and d == n}

    lineas += _circuitos(a["sin_diferencial"], b["sin_diferencial"], "sin diferencial", notas, cuenta,
                         dudas_de(dudas_a, -1), dudas_de(dudas_b, -1), manda_a, movidos, saltar)
    for n, (ia, ib) in enumerate(parejas):
        da = a["diferenciales"][ia] if ia is not None else None
        db = b["diferenciales"][ib] if ib is not None else None
        donde = f"diferencial {n + 1}"
        if da is None or db is None:
            uno = da or db
            suyos = _circuitos(da["circuitos"] if da else [], db["circuitos"] if db else [], donde, notas, cuenta,
                               dudas_de(dudas_a, ia), dudas_de(dudas_b, ib), manda_a, movidos, saltar)
            if da is None and db["circuitos"] and not suyos:
                notas.insert(0, f"un lector separa en otro diferencial ({db['calibre']} {db['ma']} mA) "
                                "circuitos que el otro cuelga juntos")
                continue                      # sus circuitos ya están contados en otro sitio
            cuenta["datos"] += 2
            notas.append(f"{donde}: solo lo ve uno de los dos")
            lineas.append(f"DIF {uno['calibre'].replace(' A', '? A')} {uno['ma']}? mA")
            lineas += suyos
            continue
        cuenta["datos"] += 2
        igual_c = da["calibre"] == db["calibre"]
        calibre, duda_c = _valor(da["calibre"], db["calibre"], notas, f"calibre del {donde}",
                                 ("dif_calibre", ia, None) in dudas_a and ("dif_calibre", ib, None) in dudas_b,
                                 manda_a and ("dif_calibre", ia, None) not in dudas_a)
        ma, duda_m = _valor(da["ma"], db["ma"], notas, f"sensibilidad del {donde} (mA)",
                            ("ma", ia, None) in dudas_a and ("ma", ib, None) in dudas_b)
        # si un circuito de aquí cuelga, según el otro lector, de un diferencial de otra sensibilidad, es duda
        if not duda_m and any(id(c) in movidos and ma_en_b.get(id(movidos[id(c)])) != da["ma"]
                              for c in da["circuitos"]):
            duda_m = True
            notas.insert(0, f"sensibilidad del {donde} (mA): hay circuitos que el otro lector "
                            "cuelga de un diferencial con otra sensibilidad")
        if not duda_c:
            cuenta["iguales" if igual_c else "local"] += 1
        cuenta["iguales"] += not duda_m
        lineas.append(f"DIF {calibre.replace(' A', '? A') if duda_c else calibre} {ma}{'?' if duda_m else ''} mA")
        lineas += _circuitos(da["circuitos"], db["circuitos"], donde, notas, cuenta,
                             dudas_de(dudas_a, ia), dudas_de(dudas_b, ib), manda_a, movidos, saltar)
    return "\n".join(lineas), {**cuenta, "notas": notas}


# ---------------------------------------------------------------------------
# 5. EL GIRO DE LA HOJA
# ---------------------------------------------------------------------------
def _calibres_de(cuadro: dict, rotulo: str) -> list:
    return [c["calibre"] for c, _ in _todos(cuadro) if parecido(c["leido"], rotulo) >= 0.8]


def preguntas_al_juez(texto: str, a: dict, b: dict) -> dict:
    """Una pregunta cerrada por cada duda que el juez puede resolver: {nº de línea: pregunta}.
    Solo calibres (interruptor general y circuitos). La sensibilidad de un diferencial
    no se le pregunta: sigue necesitando que coincidan los dos lectores."""
    preguntas = {}
    for n, linea in enumerate(texto.split("\n")):
        if "?" not in linea:
            continue
        if linea.startswith("IGA"):
            opciones = sorted({x for x in (a["iga"], b["iga"]) if x})
            if len(opciones) == 2:
                preguntas[n] = {"type": "choice", "instructions": "En la cabecera del esquema, ¿qué calibre tiene escrito "
                                "el interruptor general (el primero, arriba, del que cuelga todo)?",
                                "criteria": {**{o[:-2]: f"pone {o[:-2]}" for o in opciones},
                                             "otro": "pone otra cosa o no se lee"}}
            continue
        circuito = re.fullmatch(r"- (\d+x\d+)\?? A (.+)", linea)
        if not circuito:
            continue
        rotulo = circuito.group(2).strip()
        de_a, de_b = _calibres_de(a, rotulo), _calibres_de(b, rotulo)
        opciones = sorted(set(de_a + de_b))
        if len(opciones) >= 2:
            preguntas[n] = {"type": "choice", "instructions": f"¿Qué calibre tiene escrito el magnetotérmico del circuito "
                            f"rotulado «{rotulo}»?",
                            "criteria": {**{o[:-2]: f"pone {o[:-2]}" for o in opciones},
                                         "otro": "pone otra cosa o no se lee"}}
        elif len(opciones) == 1 and not (de_a and de_b):          # solo lo ve un lector: ¿está de verdad?
            preguntas[n] = {"type": "noul", "instructions": f"¿Hay en el boceto un circuito rotulado «{rotulo}» "
                            f"con un magnetotérmico de {opciones[0][:-2]}?"}
    return preguntas


def juzgar(foto_b64: str, texto: str, a: dict, b: dict) -> tuple[str, list]:
    """El tercer modelo. Las dudas que dejan los dos lectores se las pregunta a un
    modelo de decisión (Gemini Decisions) enseñándole la foto: no escribe, elige
    entre las opciones y da una probabilidad. Una duda se da por resuelta solo si
    esa probabilidad pasa el umbral; si no, se queda como duda para el técnico.
    Devuelve (texto, notas de lo resuelto). Si el juez no contesta, no cambia nada."""
    preguntas = preguntas_al_juez(texto, a, b)
    if not preguntas or not config.VISION_JUEZ or not nube_activa():
        return texto, []
    cuerpo = {"model": config.VISION_JUEZ_MODEL,
              "input": [{"type": "text", "text": "Foto de un boceto a mano del esquema unifilar de un cuadro eléctrico."},
                        {"type": "image", "data": foto_b64, "mime_type": "image/jpeg"}],
              "questions": {f"l{n}": p for n, p in preguntas.items()}}
    try:
        respuestas = _post("https://generativelanguage.googleapis.com/v1beta/decisions", cuerpo,
                           {"x-goog-api-key": config.GEMINI_API_KEY.strip()}, config.VISION_NUBE_ESPERA).get("answers", {})
    except (OSError, http.client.HTTPException, ValueError) as error:
        log.warning("el juez no contesta: %s %s", type(error).__name__, getattr(error, "code", ""))
        return texto, []
    lineas, resueltas = texto.split("\n"), []
    for n, pregunta in preguntas.items():
        r = respuestas.get(f"l{n}") or {}
        if pregunta["type"] == "choice":
            elegido, seguro = r.get("choice"), r.get("confidence", 0)
            if elegido in (None, "otro") or seguro < config.VISION_JUEZ_UMBRAL:
                continue
            lineas[n] = re.sub(r"\d+x\d+\?? A", f"{elegido} A", lineas[n], count=1)
        else:
            si = r.get("noul", 0.5)
            if 1 - si >= config.VISION_JUEZ_UMBRAL:
                # el juez está seguro de que NO está: lo vio un solo lector y la foto no lo confirma
                resueltas.append(f"juez: «{lineas[n].lstrip('- ').replace('? A', ' A')}» no está en el boceto "
                                 f"({1 - si:.0%} de seguridad): no se apunta")
                lineas[n] = None
                continue
            if si < config.VISION_JUEZ_UMBRAL:
                continue
            seguro = si
            lineas[n] = lineas[n].replace("? A", " A", 1)
        resueltas.append(f"juez: «{lineas[n].lstrip('- ')}» ({seguro:.0%} de seguridad)")
    return "\n".join(l for l in lineas if l is not None), resueltas


def _datos(cuadro: dict | None) -> int:
    if not cuadro:
        return 0
    return (bool(cuadro["iga"]) + len(cuadro["sin_diferencial"])
            + sum(1 + len(d["circuitos"]) for d in cuadro["diferenciales"]))


UNA_FOTO_A_LA_VEZ = threading.Lock()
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
    cuadro = agente.leer_boceto(texto)
    if not _datos(cuadro):            # contestó, pero sin ningún dato del cuadro: es como no haber leído
        return None, ""
    return cuadro, texto


def _huecos(cuadro: dict | None) -> int:
    """Circuitos sin rótulo. El lector de la nube a veces escribe un diferencial como
    si fuera un circuito («- 2x25 A» a secas): la lectura pierde la estructura."""
    if not cuadro:
        return 99
    return sum(1 for c, _ in _todos(cuadro) if not _clave(c["leido"])) + len(cuadro.get("no_entendidas", []))


def leer_nube_cuadro(imagen, giro: int = 0, intentos: int = 3) -> dict | None:
    """La nube no lee igual dos veces. Si una lectura sale sin estructura (circuitos
    sin rótulo) se pide otra, hasta tres, y se queda la que menos huecos tenga."""
    mejor = None
    for _ in range(intentos):
        cuadro = _leer_como_cuadro(leer_nube, imagen, giro)[0]
        if cuadro is None and "leer_nube" in FALLOS:
            break                                   # no contesta: no insistir
        if _huecos(cuadro) < _huecos(mejor):
            mejor = cuadro
        if _huecos(mejor) == 0:
            break
    return mejor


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
    with UNA_FOTO_A_LA_VEZ:           # FALLOS es del módulo: dos fotos a la vez se pisarían
        return _leer_foto(imagen, giro)


def _leer_foto(imagen: Image.Image, giro: int | None) -> dict:
    FALLOS.clear()
    nube = leer_nube_cuadro(imagen, giro or 0) if nube_activa() else None
    local = None
    if config.VISION_LOCAL:
        if giro is None:
            giro, rapido = elegir_giro(imagen, nube)   # el pase rápido de ese giro ya está hecho
        else:
            rapido = _leer_como_cuadro(leer_local_rapido, imagen, giro)[0]
        if rapido is None and "leer_local_rapido" in FALLOS:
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
        texto, juez = juzgar(a_base64(imagen, giro), texto, local, nube)     # las dudas, al modelo de decisión
        resultado.update(texto=texto, **cuenta, juez=len(juez))
        resultado["notas"] = juez + resultado["notas"]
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
    lineas += [f"- {cal(c['calibre'], ('calibre', -1, k) in dudas)} {c['leido']}"
               for k, c in enumerate(cuadro["sin_diferencial"])]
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
    local = resultado.get("local", 0)
    juez = resultado.get("juez", 0)
    dudas = resultado["datos"] - resultado["iguales"] - local - juez
    frase = (f"La foto la han leído dos modelos por separado: coinciden en {resultado['iguales']} "
             f"de {resultado['datos']} datos.")
    if local:
        frase += f" En {local} calibres no coinciden y me quedo con el modelo local."
    if juez:
        frase += f" {juez} duda(s) las ha resuelto el modelo de decisión mirando la foto."
    if dudas > 0:
        frase += f" {dudas} quedan como duda y te los pregunto."
    if resultado["notas"]:
        frase += "\n" + "\n".join(f"- {n}" for n in resultado["notas"][:8])
        if len(resultado["notas"]) > 8:
            frase += f"\n- … y {len(resultado['notas']) - 8} más"
    return frase
