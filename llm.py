# -*- coding: utf-8 -*-
"""
Llamadas al LLM (gemma3:4b en Ollama) en un solo sitio.

Todo lo que controla la salida del modelo está aquí y se pasa siempre:
  - system prompt (en los mensajes)
  - formato: None = texto libre, o un JSON Schema = salida estructurada
  - temperatura y semilla: por defecto 0 y 42, para que la misma entrada dé
    la misma salida (lo comprobé en evaluacion/experimentos_prompting.py)
  - tope de longitud (num_predict): sin él, alguna vez el modelo entra en bucle
    repitiendo lo mismo y no para (me pasó en los experimentos: una llamada
    estuvo hora y media). El cuadro más grande en JSON no llega a 700 tokens.
"""
import json

import ollama

import config

_ollama = ollama.Client(host=config.OLLAMA_HOST)


def chat(mensajes: list[dict], formato: dict | None = None, temperatura: float = 0.0,
         semilla: int = config.SEMILLA, num_ctx: int = 4096, modelo: str | None = None,
         max_tokens: int = 1024) -> str:
    respuesta = _ollama.chat(
        model=modelo or config.LLM_MODEL,
        messages=mensajes,
        format=formato,
        options={"temperature": temperatura, "seed": semilla, "num_ctx": num_ctx,
                 "num_predict": max_tokens},
        **_pensar(),
    )
    texto = (respuesta.message.content or "").strip()
    if formato is None:
        # Aunque se pida texto plano, a veces mete negritas de markdown
        texto = texto.replace("**", "")
    return texto


def _pensar() -> dict:
    # Los modelos nuevos (gemma4, qwen3.5) "piensan" antes de contestar. Aquí las
    # respuestas son cortas y cerradas: se apaga para que tarden menos. A los que
    # no saben pensar (gemma3) no se les puede pasar el parámetro: da error.
    return {} if config.LLM_PENSAR is None else {"think": config.LLM_PENSAR}


def elegir_herramienta(mensajes: list[dict], herramientas: list[dict], temperatura: float = 0.0,
                       semilla: int = config.SEMILLA) -> tuple[str | None, dict]:
    """Tool calling de verdad: el modelo recibe las herramientas y devuelve a cuál llama."""
    respuesta = _ollama.chat(
        model=config.LLM_MODEL, messages=mensajes, tools=herramientas,
        options={"temperature": temperatura, "seed": semilla, "num_ctx": 4096, "num_predict": 256},
        **_pensar(),
    )
    llamadas = respuesta.message.tool_calls or []
    if not llamadas:
        return None, {}
    return llamadas[0].function.name, dict(llamadas[0].function.arguments or {})


def chat_json(mensajes: list[dict], esquema: dict, **opciones) -> dict:
    # Con format=esquema Ollama obliga al modelo a escribir un JSON que cumple el
    # esquema, pero lo compruebo igual: si no se puede leer, que falle aquí y no
    # más adelante con un KeyError.
    texto = chat(mensajes, formato=esquema, **opciones)
    try:
        return json.loads(texto)
    except json.JSONDecodeError as error:
        raise ValueError(f"El LLM no ha devuelto un JSON válido: {texto[:200]}") from error
