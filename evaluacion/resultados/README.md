# Resultados en bruto

Lo que sale de los scripts de `evaluacion/`. La explicación de cada cifra está en [`docs/medicion.md`](../../docs/medicion.md).

| Fichero | Qué es | Sale de |
|---|---|---|
| `bateria.md`, `.json` | Batería completa con Qwen 4, el modelo del proyecto | `lanzar_bateria` |
| `bateria_qwen4.md`, `.json` | La misma, guardada con el nombre del modelo | `lanzar_bateria` |
| `bateria_gemma3.md`, `.json` | Batería completa con gemma3:4b, el modelo con el que empecé | `lanzar_bateria` |
| `llm.md`, `.json` | Comparación de 11 modelos de texto con las mismas pruebas | `comparar_llm` |
| `prompting.md`, `.json` | Los tres experimentos de prompting, con gemma3:4b | `experimentos_prompting` |
| `prompting_gemma3.md`, `.json` | Los mismos, guardados con el nombre del modelo | `experimentos_prompting` |
| `rotulos.txt` | Modelos de embedding y umbral de rótulos | `comparar_rotulos` |
| `troceo.txt` | Los tres troceos de la normativa | `comparar_troceo` |
| `foto_revisor.md` | Lectura de la foto con un lector y un revisor (lo que usa el agente) | `medir_revisor` |
| `foto.md` | Lectura de la foto con el montaje anterior de dos lectores | `medir_foto` |
