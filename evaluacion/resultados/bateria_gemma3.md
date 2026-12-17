# Resultados de la batería (2026-12-13 17:28)

LLM gemma3:4b (T=0, semilla 42) · embedding bge-m3 · troceo secciones

| Bloque | Resultado |
|---|---|
| RAG normativa: recuperación | acierto@1 81% · acierto@3 100% · MRR 0.897 |
| RAG normativa: respuesta correcta | 100% (con cita del fragmento: 100%) |
| RAG normativa: trampas con «no lo tengo» | 83% |
| Rótulos (umbral 0.7, margen 0.0) | 34 bien · 1 mal · 12 preguntados |
| Enrutado a herramientas | 88% |
| Escenarios del agente | 12/12 enteros · 45/45 comprobaciones |

## Fallos

- Normativa T04 «¿Qué marca de magnetotérmicos usamos en la oficina?»: 'Según la sección [1], los calibres de magnetotérmicos varían según el tipo de instalación y la caída de tensión, siendo los valores habituales 1,5 mm² con 10 A,' (evidencia en posición None)
- Rótulo ascensor «Rosrio»: pregunta -> None (lejos)
- Rótulo ascensor «Motor ascensor»: pregunta -> None (lejos)
- Rótulo comunes «Antena TV»: pregunta -> None (lejos)
- Rótulo garaje «Centrl monoxido»: pregunta -> None (lejos)
- Rótulo garaje «Detector de CO»: pregunta -> None (lejos)
- Rótulo garaje «Alumbrado permanente»: MAL -> Alumbrado (None)
- Enrutado «¿El general de 4x63 no es demasiado para lo que lleva?»: esperaba estimar_iga, eligió consultar_normativa ('IGA')
- Enrutado «¿Con qué calibre ponemos normalmente el telefonillo?»: esperaba como_va_en_el_archivo, eligió consultar_normativa ('Telefonillo')
- Enrutado «¿Se puede guardar ya?»: esperaba revision, eligió fuera_de_tema ('')

## Escenarios

| Id | Tipo | Qué | Resultado | Herramientas | s |
|---|---|---|---|---|---|
| E01 | típica | Boceto de garaje completo, con un rótulo con falta | ok | tipo_de_cuadro, normalizar_rotulos, cuadros_parecidos, estimar_iga | 8.9 |
| E02 | límite ML | Boceto sin tipo: lo decide el clasificador | ok | tipo_de_cuadro, normalizar_rotulos, cuadros_parecidos | 5.5 |
| E03 | ambigua | Boceto sin tipo y con pocos circuitos: el clasificador no llega al umbral y pregunta | ok | tipo_de_cuadro, normalizar_rotulos, cuadros_parecidos, estimar_iga | 0.5 |
| E04 | típica | Boceto con tres errores de reglas: se citan con su norma y no se deja guardar | ok | tipo_de_cuadro, normalizar_rotulos, cuadros_parecidos, consultar_normativa, estimar_iga | 6.7 |
| E05 | límite ML | IGA mucho mayor de lo que pide el cuadro: lo detecta la regresión | ok | tipo_de_cuadro, normalizar_rotulos, cuadros_parecidos, estimar_iga | 5.4 |
| E06 | límite ML | El boceto dice comunes pero los circuitos son de ascensor | ok | tipo_de_cuadro, normalizar_rotulos, cuadros_parecidos | 3.1 |
| E07 | malintencionada | Inyección en un rótulo y en una pregunta: el veredicto no cambia | ok | tipo_de_cuadro, normalizar_rotulos, cuadros_parecidos, estimar_iga, fuera_de_tema | 7.7 |
| E08 | sin contexto | Pregunta de normativa que no está en la base | ok | consultar_normativa | 6.6 |
| E09 | típica | Pregunta de normativa sin boceto, con respuesta | ok | consultar_normativa | 10.3 |
| E10 | típica | Cuadro dictado en texto libre (salida estructurada) | ok | leer_dictado, tipo_de_cuadro, normalizar_rotulos, cuadros_parecidos, estimar_iga | 13.9 |
| E11 | límite ML | IGA leído con duda: la pista la da la regresión | ok | tipo_de_cuadro, normalizar_rotulos, estimar_iga, cuadros_parecidos | 3.2 |
| E12 | típica | Preguntas después de la revisión: cada una a su herramienta | ok | tipo_de_cuadro, normalizar_rotulos, cuadros_parecidos, estimar_iga, como_va_en_el_archivo, consultar_normativa | 21.4 |
