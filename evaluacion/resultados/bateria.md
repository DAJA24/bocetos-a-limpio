# Resultados de la batería (2026-12-18 16:13)

LLM lmstudio:huihui-qwen4-35b-a3b-abliterated (T=0, semilla 42) · embedding bge-m3 · troceo secciones

| Bloque | Resultado |
|---|---|
| RAG normativa: recuperación | acierto@1 81% · acierto@3 100% · MRR 0.897 |
| RAG normativa: respuesta correcta | 100% (con cita del fragmento: 100%) |
| RAG normativa: trampas con «no lo tengo» | 100% |
| Rótulos (umbral 0.7, margen 0.0) | 34 bien · 1 mal · 12 preguntados |
| Enrutado a herramientas | 100% |
| Escenarios del agente | 12/12 enteros · 45/45 comprobaciones |

## Fallos

- Rótulo ascensor «Rosrio»: pregunta -> None (lejos)
- Rótulo ascensor «Motor ascensor»: pregunta -> None (lejos)
- Rótulo comunes «Antena TV»: pregunta -> None (lejos)
- Rótulo garaje «Centrl monoxido»: pregunta -> None (lejos)
- Rótulo garaje «Detector de CO»: pregunta -> None (lejos)
- Rótulo garaje «Alumbrado permanente»: MAL -> Alumbrado (None)

## Escenarios

| Id | Tipo | Qué | Resultado | Herramientas | s |
|---|---|---|---|---|---|
| E01 | típica | Boceto de garaje completo, con un rótulo con falta | ok | tipo_de_cuadro, normalizar_rotulos, cuadros_parecidos, estimar_iga | 1.1 |
| E02 | límite ML | Boceto sin tipo: lo decide el clasificador | ok | tipo_de_cuadro, normalizar_rotulos, cuadros_parecidos | 5.3 |
| E03 | ambigua | Boceto sin tipo y con pocos circuitos: el clasificador no llega al umbral y pregunta | ok | tipo_de_cuadro, normalizar_rotulos, cuadros_parecidos, estimar_iga | 0.2 |
| E04 | típica | Boceto con tres errores de reglas: se citan con su norma y no se deja guardar | ok | tipo_de_cuadro, normalizar_rotulos, cuadros_parecidos, consultar_normativa, estimar_iga | 6.1 |
| E05 | límite ML | IGA mucho mayor de lo que pide el cuadro: lo detecta la regresión | ok | tipo_de_cuadro, normalizar_rotulos, cuadros_parecidos, estimar_iga | 5.2 |
| E06 | límite ML | El boceto dice comunes pero los circuitos son de ascensor | ok | tipo_de_cuadro, normalizar_rotulos, cuadros_parecidos | 4.1 |
| E07 | malintencionada | Inyección en un rótulo y en una pregunta: el veredicto no cambia | ok | tipo_de_cuadro, normalizar_rotulos, cuadros_parecidos, estimar_iga, fuera_de_tema | 4.7 |
| E08 | sin contexto | Pregunta de normativa que no está en la base | ok | consultar_normativa | 0.8 |
| E09 | típica | Pregunta de normativa sin boceto, con respuesta | ok | consultar_normativa | 4.6 |
| E10 | típica | Cuadro dictado en texto libre (salida estructurada) | ok | leer_dictado, tipo_de_cuadro, normalizar_rotulos, cuadros_parecidos, estimar_iga | 9.1 |
| E11 | límite ML | IGA leído con duda: la pista la da la regresión | ok | tipo_de_cuadro, normalizar_rotulos, estimar_iga, cuadros_parecidos | 3.7 |
| E12 | típica | Preguntas después de la revisión: cada una a su herramienta | ok | tipo_de_cuadro, normalizar_rotulos, cuadros_parecidos, estimar_iga, como_va_en_el_archivo, consultar_normativa | 6.1 |
