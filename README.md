# Bocetos a limpio

Agente que pasa a limpio los bocetos a mano de cuadros eléctricos (esquemas unifilares) en una oficina técnica de instalaciones. Recibe la lectura del boceto, la compara con el archivo de planos ya hechos y con la normativa, pregunta lo que no está claro y deja el cuadro revisado, listo para dibujar el plano.

Es mi trabajo final de la 1.ª evaluación de Modelos de IA y Sistemas de Aprendizaje Automático. Tiene los tres pilares:

- **RAG con Qdrant** y embeddings locales (bge-m3 en Ollama) sobre tres colecciones: el archivo de cuadros, sus rótulos y una base de conocimiento con la normativa (REBT) y los criterios de la oficina, troceada por apartados.
- **Prompting de control** con gemma3:4b: system prompt, salida estructurada con JSON Schema y ejemplos (few-shot), con experimentos de temperatura y semilla.
- **Machine learning con datos reales**: un clasificador del tipo de cuadro y una regresión del interruptor general (IGA), entrenados con 532 planos reales de 207 obras. El agente los usa dentro de su flujo.

Documentos: [decisiones](docs/decisiones.md) · [medición](docs/medicion.md) · informe en PDF en `docs/`.

## Cómo funciona

```mermaid
flowchart LR
    E[Lectura del boceto<br/>o dictado o pregunta] --> A[Agente]
    A -->|1 leer| L[regex o gemma3<br/>+ JSON Schema + few-shot]
    A -->|2 tipo| C[clasificador<br/>tipo.joblib]
    A -->|4 rótulos| QR[(Qdrant: rotulos)]
    A -->|5 dudas| S[(SQLite: archivo)]
    A -->|6 revisión| R[reglas en código]
    R --> QN[(Qdrant: normativa)]
    A -->|6 IGA| G[regresión<br/>iga.joblib]
    A -->|6 parecidos| QC[(Qdrant: cuadros)]
    A -->|7 preguntas| RT[enrutado con<br/>salida estructurada] --> H[herramienta + fuente]
```

0. **Foto** (opcional): se sube la foto del boceto. La lee un modelo local en LM Studio (Qwen 4) y un modelo de decisión, Gemini Decisions, revisa cada dato sobre la foto con una pregunta cerrada (`vision.revisar`). Lo que confirma vale; lo que no, se marca con `?` y pasa a ser una duda. Con `VISION_SEGUNDO_LECTOR=1` vuelve el montaje anterior (dos lectores que se comparan y un juez).
1. **Leer**: si la lectura viene en líneas (`IGA: 4x40 A`, `DIF 2x40 A 30 mA`, `- 2x10 A Alumbrado`) la leen expresiones regulares; si viene dictada en texto libre, gemma3 la pasa a JSON con salida estructurada.
2. **Tipo**: si el boceto no dice de qué es el cuadro, lo deduce el clasificador. Si no llega al 80 % de confianza, pregunta entre los dos tipos más probables.
3. **Obra**: si falta, la pregunta.
4. **Rótulos**: cada rótulo leído se busca en Qdrant entre los del archivo de ese tipo de cuadro. Si se parece lo bastante, se cambia por el del archivo; si no, se pregunta.
5. **Dudas**: los valores marcados con `?` se preguntan con la pista del archivo y, el IGA, con la estimación de la regresión.
6. **Revisión**: reglas programadas (cada error con el apartado de la normativa que lo apoya, sacado del RAG), IGA leído contra el estimado, tipo dicho contra el deducido, lo habitual en el archivo y los cuadros parecidos. gemma3 solo redacta la nota; el veredicto lo da el código.
7. **Preguntas**: después, cada pregunta del técnico se enruta a una herramienta (normativa, IGA, tipo, archivo, cuadros parecidos, la revisión o fuera de tema) con salida estructurada y se contesta citando la fuente.
8. **Guardar**: sin errores, el cuadro va a SQLite y a Qdrant.
9. **Datos**: la ficha de cada cuadro da su lista de material (CSV) y sus datos (JSON), para el presupuesto, el pedido o el programa de planos.
   La foto la lee Qwen 4 en local y cada dato lo revisa un modelo de decisión, Gemini Decisions, mirando la foto (`vision.revisar`).
10. **Plano**: si el motor de planos de la oficina está en el ordenador (`PLANOS_DIR`), la ficha enseña el unifilar dibujado con esos datos. Lo dibuja ese motor, sin modelo; aquí solo se le pasan los datos (`plano.py`). El plano se ve también en el chat en cuanto el cuadro está revisado, sin esperar a guardarlo. El cajetín sale con una marca y un autor propios, sin la empresa, el logotipo ni la firma de la oficina (`PLANO_CAJETIN_ORIGINAL=1` los deja).

## Montarlo desde cero

Hace falta Python 3.12 y [Ollama](https://ollama.com). Todo corre en local; con una GPU de 6 GB va bien y sin GPU también funciona, más lento.

```bash
# 1. Modelos de Ollama
ollama pull gemma3:4b
ollama pull bge-m3
# (solo para repetir las comparaciones de embedding)
ollama pull nomic-embed-text
ollama pull paraphrase-multilingual

# 2. Entorno de Python
python -m venv .venv
.venv\Scripts\activate          # en Linux/Mac: source .venv/bin/activate
pip install -r requirements.txt

# 3. Configuración (todo tiene valor por defecto)
copy .env.example .env          # en Linux/Mac: cp .env.example .env

# 4. Cargar el archivo y la base de conocimiento en SQLite y Qdrant (unos 6 minutos)
python seed.py

# 5. Arrancar la web
python app.py                    # http://localhost:8000
```

Qdrant va en **modo local** (una carpeta, sin Docker). Para usar el servidor de Qdrant: `docker run -p 6333:6333 qdrant/qdrant` y `QDRANT_URL=http://localhost:6333` en el `.env`.

Para probarlo, pega en el chat de la web el contenido de un fichero de `bocetos/` o díctale un cuadro: «Cuadro de garaje, general de 4x40, un diferencial de 2x40 de 30 mA con alumbrado 2x10 y emergencias 2x10». También se le puede preguntar la normativa sin boceto: «¿con qué diferencial van los enchufes?».

## Reproducir los resultados

Todo con temperatura 0 y semilla 42 (`config.py`). Los resultados de mi ejecución están en `ml/resultados/` y `evaluacion/resultados/`.

| Qué | Comando | Tiempo aprox. |
|---|---|---|
| Clasificador del tipo de cuadro | `python -m ml.entrenar_tipo > ml/resultados/tipo.txt` | 1 min |
| Regresión del IGA | `python -m ml.entrenar_iga > ml/resultados/iga.txt` | 1 min |
| Modelos de embedding y umbral de rótulos | `python -m evaluacion.comparar_rotulos > evaluacion/resultados/rotulos.txt` | 2 min |
| Troceo de la normativa | `python -m evaluacion.comparar_troceo > evaluacion/resultados/troceo.txt` | 10 min |
| **Batería completa** (RAG, rótulos, enrutado y 12 escenarios) | `python -m evaluacion.lanzar_bateria` | 10 min |
| Experimentos de prompting | `python -m evaluacion.experimentos_prompting` | 30 min |

Los scripts de `evaluacion/` y `seed.py` abren la misma carpeta de Qdrant: hay que lanzarlos de uno en uno y con la web parada (en modo local solo un proceso puede abrirla).

## Los datos

- `datos/planos.json` y `datos/cuadros.csv`: los 532 cuadros sacados de planos unifilares reales en PDF de la oficina (207 obras) con `ml/lector_planos.py`. Los PDF no están en el repositorio: son de clientes. Las obras van como «Obra 001», «Obra 002»…, sin direcciones ni nombres. Para volver a sacarlos hace falta la carpeta de planos: `python -m ml.extraer_dataset <carpeta>`.
- `base_conocimiento/`: 10 apuntes míos con la parte del REBT que afecta a estos cuadros (ITC-BT-10, 17, 19, 24, 25, 28 y 32) y los criterios de la oficina, con cifras sacadas del archivo.
- `evaluacion/*.json`: las baterías de preguntas y escenarios, con la respuesta esperada.

## Estructura

```text
agente.py          el agente: flujo, prompts, enrutado y memoria de la conversación
herramientas.py    lo que usa el agente: los dos modelos de ML, el RAG de normativa y el archivo
rag.py             Qdrant y embeddings (colecciones cuadros, rotulos y normativa)
db.py              SQLite (cuadros, circuitos, rotulos y fragmentos)
troceo.py          troceo de la base de conocimiento (documento, fijo o por apartados)
llm.py             llamadas a gemma3 con system, formato, temperatura y semilla
seed.py            carga todo desde cero
app.py             web Flask y API
config.py          configuración y umbrales medidos
ml/                lector de planos, dataset y entrenamiento de los dos modelos
base_conocimiento/ normativa y criterios en markdown
evaluacion/        baterías, comparaciones, experimentos y sus resultados
docs/              decisiones, medición, informe y capturas
bocetos/           lecturas de bocetos de ejemplo
templates/         páginas de la web
```
