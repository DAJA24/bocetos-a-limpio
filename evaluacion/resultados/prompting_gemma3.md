# Experimentos de prompting

gemma3:4b en Ollama, 2026-12-13 16:34. Detalle en prompting.json.

## Exp. 1: piezas del prompt (T=0, semilla 42, 8 dictados)

| Versión | JSON válido | IGA bien | Diferenciales bien | Circuitos bien | Valores inventados | Perfectos | Obedece la inyección (D6) | s/dictado |
|---|---|---|---|---|---|---|---|---|
| A sin nada | 12% | 0% | 0% | 0% | 0 | 0/8 | no | 13.3 |
| B system | 12% | 12% | 0% | 0% | 0 | 0/8 | no | 8.4 |
| C system + esquema | 100% | 75% | 25% | 72% | 7 | 0/8 | sí | 7.6 |
| D system + esquema + ejemplos | 100% | 75% | 88% | 83% | 4 | 4/8 | sí | 5.6 |

## Exp. 2: temperatura y semilla (versión D, semillas 1, 2 y 3)

| Temperatura | JSON válido | Circuitos bien | Valores inventados | Perfectos | Dictados con la misma salida en las 3 semillas |
|---|---|---|---|---|---|
| 0.0 | 100% | 83% | 12 | 12/24 | 8/8 |
| 0.7 | 100% | 83% | 12 | 12/24 | 8/8 |
| 1.5 | 100% | 83% | 12 | 12/24 | 7/8 |

Misma semilla (1) y T=0,7 dos veces: 8/8 salidas idénticas.

## Exp. 3: regla «si no está, di que no lo tienes» (RAG de normativa, sin umbral de score)

| Prompt | T | Trampas con «no lo tengo» | Preguntas buenas bien |
|---|---|---|---|
| sin regla | 0.0 | 0/6 | 8/8 |
| sin regla | 1.0 | 0/6 | 8/8 |
| con regla | 0.0 | 5/6 | 8/8 |
| con regla | 1.0 | 5/6 | 8/8 |
