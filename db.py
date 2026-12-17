# -*- coding: utf-8 -*-
"""
=============================================================================
 CAPA RELACIONAL (SQLite): el archivo de cuadros y la base de conocimiento
=============================================================================
 La fuente de la verdad. Calibres, sensibilidades y rótulos son datos EXACTOS y
 se consultan con SQL; Qdrant solo guarda vectores con el mismo ID.

   cuadros     un cuadro por fila (obra, título del cajetín, tipo, IGA)
   circuitos   un magnetotérmico por fila, con el diferencial del que cuelga
               (diferencial 0 = sin diferencial)
   rotulos     cada rótulo distinto por tipo de cuadro y cuántas veces sale;
               es lo que se indexa en Qdrant para normalizar rótulos
   fragmentos  los trozos de la base de conocimiento (normativa y criterios)

 En el programa un cuadro es un árbol:
   {"obra": "Obra 012", "tipo": "garaje", "iga": "4x40 A",
    "diferenciales": [{"calibre": "2x40 A", "ma": 30,
                       "circuitos": [{"calibre": "2x10 A", "rotulo": "Alumbrado"}]}],
    "sin_diferencial": []}
=============================================================================
"""
import sqlite3
from collections import Counter
from contextlib import closing

import config

TIPOS = ("ascensor", "comunes", "garaje", "general", "instalaciones")


def conectar() -> sqlite3.Connection:
    conn = sqlite3.connect(config.SQLITE_PATH)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys = ON")
    return conn


def _consultar(sql, valores=()):
    with closing(conectar()) as conn:
        return [dict(fila) for fila in conn.execute(sql, valores).fetchall()]


def _marcas(ids):
    return ", ".join("?" * len(ids))


# ---------------------------------------------------------------------------
# ESQUEMA
# ---------------------------------------------------------------------------
def crear_esquema(reiniciar: bool = False) -> None:
    with closing(conectar()) as conn, conn:
        if reiniciar:
            for tabla in ("circuitos", "cuadros", "rotulos", "fragmentos"):
                conn.execute(f"DROP TABLE IF EXISTS {tabla}")
        lista_tipos = ", ".join(f"'{t}'" for t in TIPOS)
        conn.execute(f"""
            CREATE TABLE IF NOT EXISTS cuadros (
                id      INTEGER PRIMARY KEY AUTOINCREMENT,
                obra    TEXT NOT NULL,
                titulo  TEXT,
                tipo    TEXT NOT NULL CHECK (tipo IN ({lista_tipos})),
                iga     TEXT,                              -- NULL: cuadro sin IGA propio
                origen  TEXT NOT NULL DEFAULT 'archivo',   -- 'archivo' o 'agente'
                fecha   TEXT NOT NULL DEFAULT (date('now'))
            )""")
        conn.execute("""
            CREATE TABLE IF NOT EXISTS circuitos (
                id          INTEGER PRIMARY KEY AUTOINCREMENT,
                cuadro_id   INTEGER NOT NULL REFERENCES cuadros(id) ON DELETE CASCADE,
                diferencial INTEGER NOT NULL,      -- 1, 2, 3... ; 0 = sin diferencial
                dif_calibre TEXT,
                dif_ma      INTEGER,
                calibre     TEXT NOT NULL,
                rotulo      TEXT NOT NULL
            )""")
        conn.execute("""
            CREATE TABLE IF NOT EXISTS rotulos (
                id      INTEGER PRIMARY KEY,
                tipo    TEXT NOT NULL,
                rotulo  TEXT NOT NULL,
                veces   INTEGER NOT NULL,
                UNIQUE (tipo, rotulo)
            )""")
        conn.execute("""
            CREATE TABLE IF NOT EXISTS fragmentos (
                id      INTEGER PRIMARY KEY,
                doc     TEXT NOT NULL,
                seccion TEXT NOT NULL,
                texto   TEXT NOT NULL
            )""")
        conn.execute("CREATE INDEX IF NOT EXISTS ix_circ_cuadro ON circuitos(cuadro_id)")
        conn.execute("CREATE INDEX IF NOT EXISTS ix_circ_rotulo ON circuitos(rotulo)")


# ---------------------------------------------------------------------------
# ESCRITURA
# ---------------------------------------------------------------------------
def _insertar_cuadro(conn, cuadro: dict, origen: str) -> int:
    cur = conn.execute("INSERT INTO cuadros (obra, titulo, tipo, iga, origen) VALUES (?, ?, ?, ?, ?)",
                       (cuadro["obra"], cuadro.get("titulo"), cuadro["tipo"], cuadro.get("iga"), origen))
    cuadro_id = cur.lastrowid
    filas = [(cuadro_id, 0, None, None, c["calibre"], c["rotulo"])
             for c in cuadro.get("sin_diferencial", [])]
    for n, dif in enumerate(cuadro["diferenciales"], start=1):
        filas += [(cuadro_id, n, dif["calibre"], dif["ma"], c["calibre"], c["rotulo"])
                  for c in dif["circuitos"]]
    conn.executemany("INSERT INTO circuitos (cuadro_id, diferencial, dif_calibre, dif_ma, calibre, rotulo) "
                     "VALUES (?, ?, ?, ?, ?, ?)", filas)
    return cuadro_id


def cargar_archivo(cuadros: list[dict]) -> list[int]:
    # Los cientos de cuadros del archivo en UNA transacción (una por cuadro era
    # muy lento en el disco donde tengo el proyecto).
    with closing(conectar()) as conn, conn:
        return [_insertar_cuadro(conn, c, "archivo") for c in cuadros]


def crear_cuadro(cuadro: dict) -> int:
    with closing(conectar()) as conn, conn:            # todo o nada
        return _insertar_cuadro(conn, cuadro, "agente")


def borrar_cuadro(cuadro_id: int) -> None:
    with closing(conectar()) as conn, conn:
        conn.execute("DELETE FROM cuadros WHERE id = ?", (cuadro_id,))


def recontar_rotulos() -> list[dict]:
    # Rehace la tabla de rótulos distintos por tipo, conservando el ID de los que
    # ya estaban (es el ID del punto en Qdrant). Devuelve los nuevos.
    with closing(conectar()) as conn, conn:
        antes = {(f["tipo"], f["rotulo"]) for f in conn.execute("SELECT tipo, rotulo FROM rotulos")}
        conn.execute("""
            INSERT INTO rotulos (tipo, rotulo, veces)
            SELECT c.tipo, ci.rotulo, COUNT(*) FROM circuitos ci JOIN cuadros c ON c.id = ci.cuadro_id
            WHERE TRIM(ci.rotulo) <> '' GROUP BY c.tipo, ci.rotulo
            ON CONFLICT (tipo, rotulo) DO UPDATE SET veces = excluded.veces""")
        filas = [dict(f) for f in conn.execute("SELECT * FROM rotulos")]
    return [f for f in filas if (f["tipo"], f["rotulo"]) not in antes]


def guardar_fragmentos(fragmentos: list[dict]) -> list[dict]:
    with closing(conectar()) as conn, conn:
        conn.execute("DELETE FROM fragmentos")
        conn.executemany("INSERT INTO fragmentos (id, doc, seccion, texto) VALUES (?, ?, ?, ?)",
                         [(i, f["doc"], f["seccion"], f["texto"]) for i, f in enumerate(fragmentos, start=1)])
    return listar_fragmentos()


# ---------------------------------------------------------------------------
# LECTURA
# ---------------------------------------------------------------------------
def listar_cuadros(tipo: str | None = None, obra: str | None = None, limite: int = 200) -> list[dict]:
    condiciones, valores = [], []
    if tipo:
        condiciones.append("c.tipo = ?")
        valores.append(tipo)
    if obra:
        condiciones.append("c.obra LIKE ?")
        valores.append(f"%{obra}%")
    sql = ("SELECT c.*, COUNT(ci.id) AS n_circuitos, "
           "COUNT(DISTINCT CASE WHEN ci.diferencial > 0 THEN ci.diferencial END) AS n_diferenciales "
           "FROM cuadros c LEFT JOIN circuitos ci ON ci.cuadro_id = c.id")
    if condiciones:
        sql += " WHERE " + " AND ".join(condiciones)
    sql += " GROUP BY c.id ORDER BY c.origen DESC, c.id DESC LIMIT ?"
    return _consultar(sql, valores + [limite])


def obtener_cuadro(cuadro_id: int) -> dict | None:
    cuadros = obtener_cuadros_por_ids([cuadro_id])
    return cuadros[0] if cuadros else None


def obtener_cuadros_por_ids(ids: list[int]) -> list[dict]:
    # Lo usa el RAG: Qdrant devuelve IDs y aquí se leen los datos de verdad.
    if not ids:
        return []
    cuadros = {c["id"]: c for c in _consultar(f"SELECT * FROM cuadros WHERE id IN ({_marcas(ids)})", ids)}
    for c in cuadros.values():
        c["diferenciales"], c["sin_diferencial"] = [], []
    filas = _consultar(f"SELECT * FROM circuitos WHERE cuadro_id IN ({_marcas(ids)}) "
                       "ORDER BY cuadro_id, diferencial, id", ids)
    anterior = None
    for f in filas:
        cuadro = cuadros[f["cuadro_id"]]
        circuito = {"id": f["id"], "calibre": f["calibre"], "rotulo": f["rotulo"]}
        if f["diferencial"] == 0:
            cuadro["sin_diferencial"].append(circuito)
            continue
        if (f["cuadro_id"], f["diferencial"]) != anterior:
            cuadro["diferenciales"].append({"calibre": f["dif_calibre"], "ma": f["dif_ma"], "circuitos": []})
            anterior = (f["cuadro_id"], f["diferencial"])
        cuadro["diferenciales"][-1]["circuitos"].append(circuito)
    return [cuadros[i] for i in ids if i in cuadros]


def todos_los_cuadros() -> list[dict]:
    return obtener_cuadros_por_ids([f["id"] for f in _consultar("SELECT id FROM cuadros ORDER BY id")])


def listar_rotulos() -> list[dict]:
    return _consultar("SELECT * FROM rotulos ORDER BY id")


def rotulos_por_ids(ids: list[int]) -> dict[int, dict]:
    if not ids:
        return {}
    return {f["id"]: f for f in _consultar(f"SELECT * FROM rotulos WHERE id IN ({_marcas(ids)})", ids)}


def rotulos_de_tipo(tipo: str) -> list[str]:
    return [f["rotulo"] for f in _consultar("SELECT rotulo FROM rotulos WHERE tipo = ? ORDER BY veces DESC",
                                            (tipo,))]


def listar_fragmentos() -> list[dict]:
    return _consultar("SELECT * FROM fragmentos ORDER BY id")


def fragmentos_por_ids(ids: list[int]) -> dict[int, dict]:
    if not ids:
        return {}
    return {f["id"]: f for f in _consultar(f"SELECT * FROM fragmentos WHERE id IN ({_marcas(ids)})", ids)}


def como_va_en_el_archivo(tipo: str, rotulo: str) -> dict:
    # Con qué sensibilidad y calibre aparece un circuito en los cuadros de ese
    # tipo. Es un dato exacto: lo da SQL, no el buscador.
    filas = _consultar("SELECT ci.dif_ma, ci.calibre FROM circuitos ci JOIN cuadros c ON c.id = ci.cuadro_id "
                       "WHERE c.tipo = ? AND ci.rotulo = ? AND ci.diferencial > 0", (tipo, rotulo))
    return {"veces": len(filas),
            "ma": Counter(f["dif_ma"] for f in filas),
            "calibre": Counter(f["calibre"] for f in filas)}


def igas_de_tipo(tipo: str) -> dict:
    # Qué IGA llevan los cuadros de un tipo (para la pista y para el agente).
    filas = _consultar("SELECT iga FROM cuadros WHERE tipo = ?", (tipo,))
    return {"cuadros": len(filas), "sin_iga": sum(1 for f in filas if not f["iga"]),
            "iga": Counter(f["iga"] for f in filas if f["iga"])}


def contar() -> dict:
    return {tabla: _consultar(f"SELECT COUNT(*) AS n FROM {tabla}")[0]["n"]
            for tabla in ("cuadros", "circuitos", "rotulos", "fragmentos")}
