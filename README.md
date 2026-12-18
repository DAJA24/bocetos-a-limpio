<div align="center">

# Bocetos a limpio

**Un agente que pasa a limpio los bocetos a mano de cuadros eléctricos:<br>de la foto del boceto al cuadro revisado, con su lista de material y su plano.**

![Python 3.12](https://img.shields.io/badge/Python-3.12-3776AB?logo=python&logoColor=white) ![Qdrant](https://img.shields.io/badge/RAG-Qdrant%20%2B%20bge--m3-DC244C) ![scikit-learn](https://img.shields.io/badge/ML-scikit--learn-F7931E?logo=scikitlearn&logoColor=white) ![Qwen 4](https://img.shields.io/badge/LLM-Qwen%204%20en%20local-6E56CF) ![Pruebas](https://img.shields.io/badge/pruebas-44%20en%20verde-2EA44F)

![Del boceto a mano al plano: la foto, el agente que la revisa y el plano limpio](docs/portada.jpg)

[Informe (PDF)](docs/Alarcon_Daniel_FinEvalIA.pdf) · [Decisiones](docs/decisiones.md) · [Medición](docs/medicion.md) · [Resultados en bruto](evaluacion/resultados/)

</div>

Trabajo final de la 1.ª evaluación de **Modelos de IA** y **Sistemas de Aprendizaje Automático** (máster de IA). Daniel Alarcón, diciembre de 2026.

## Índice

1. [El problema](#el-problema)
2. [Un ejemplo real](#un-ejemplo-real)
3. [De un vistazo](#de-un-vistazo)
4. [Resultados](#resultados)
5. [Cómo funciona](#cómo-funciona)
6. [Montarlo desde cero](#montarlo-desde-cero)
7. [Probarlo](#probarlo)
8. [Reproducir los resultados](#reproducir-los-resultados)
9. [Los datos](#los-datos)
10. [Estructura](#estructura)
11. [Lo que no va bien](#lo-que-no-va-bien)

## El problema

En una oficina técnica de instalaciones, el técnico dibuja a mano en la obra el esquema de cada cuadro eléctrico y después alguien lo pasa a limpio. Al pasarlo hay que:

- entender la letra y los números (un 25 y un 63 se confunden);
- poner cada rótulo como se pone siempre en la oficina;
- comprobar que el cuadro cumple el reglamento (REBT);
- preguntar al técnico lo que no se entiende.

Es trabajo repetitivo y es donde se cuelan los errores. El agente hace ese trabajo y **nunca da por bueno un cuadro con errores**: el veredicto lo dan reglas escritas en código, no un modelo.

## Un ejemplo real

Captura de la aplicación con un cuadro de garaje. El agente corrige dos rótulos, avisa de que el interruptor general no cuadra con lo que cuelga de él (lo dice la regresión) y de que un diferencial no es el habitual en el archivo, y dibuja el plano.

![Ejemplo: la lectura del boceto, la revisión del agente y el plano](docs/capturas/ejemplo.png)

## De un vistazo

| Pilar | Qué hay | Con qué |
|---|---|---|
| **Lectura de la foto** | Un modelo lee la foto y otro, de decisión, revisa cada dato | Qwen 4 (LM Studio) + Gemini Decisions |
| **RAG** | Tres colecciones: cuadros del archivo, sus rótulos y la normativa (REBT), troceada por apartados | Qdrant + bge-m3 en local |
| **Prompting de control** | System prompt, salida estructurada (JSON Schema) y ejemplos; experimentos de temperatura y semilla | Qwen 4 en LM Studio (experimentos hechos con gemma3:4b en Ollama) |
| **ML clásico** | Clasificador del tipo de cuadro y regresión del interruptor general | scikit-learn, 532 planos reales de 207 obras |
| **Agente** | Usa todo lo anterior como herramientas, pregunta lo que no está claro y da un veredicto | Python (el veredicto lo da el código, no el modelo) |

## Resultados

| Qué se mide | Resultado |
|---|---|
| Foto: datos firmes y correctos (4 bocetos, 48 datos) | **44**, ninguno falso, 3 dudas |
| Normativa: respuesta correcta y con cita | **26 de 26** |
| Normativa: preguntas trampa paradas | **6 de 6** |
| Dictado a datos: dictados perfectos | **8 de 8**, ningún dato inventado |
| Enrutado de preguntas a su herramienta | **25 de 25** |
| Escenarios completos del agente | **12 de 12** |
| Rótulos corregidos (47) | 34 bien, 1 mal, 12 preguntados |
| Clasificador del tipo de cuadro (test) | F1 macro 0,78 |
| Regresión del interruptor general (test) | R² 0,63 · error medio 7 A |

Medido con Qwen 4 como modelo de texto. Con gemma3:4b, el modelo ligero: 5 de 6 trampas, 4 de 8 dictados y 22 de 25 en el enrutado. El detalle, las variaciones probadas y lo que falla están en la [medición](docs/medicion.md).

<details>
<summary><b>Ver las gráficas del ML</b></summary>

| Clasificador: matriz de confusión en test | Regresión: interruptor general real frente al estimado |
|---|---|
| ![Matriz de confusión del clasificador](ml/resultados/matriz_tipo.png) | ![Regresión del interruptor general en test](ml/resultados/iga_test.png) |

</details>

## Cómo funciona

```mermaid
flowchart LR
    F[Foto del boceto] --> Q[Qwen 4 lee]
    Q --> D[Gemini Decisions<br/>revisa cada dato]
    D --> A
    T[Texto o dictado] --> A[Agente]
    A --> C[Clasificador<br/>tipo de cuadro]
    A --> R[(Qdrant<br/>rótulos · cuadros · normativa)]
    A --> G[Regresión<br/>interruptor general]
    A --> V[Reglas en código<br/>veredicto]
    V --> S[(SQLite<br/>archivo)]
    S --> M[Lista de material<br/>y datos en JSON]
    S --> P[Plano]
```

| Paso | Qué hace | Quién |
|---|---|---|
| 0. Foto | Lee la foto y revisa cada dato sobre ella. Lo que no se confirma queda como duda | Qwen 4 lee · Gemini Decisions revisa |
| 1. Leer | Pasa la lectura a datos | Expresiones regulares, o Qwen 4 si viene dictado |
| 2. Tipo | Si el boceto no lo dice, lo deduce. Con menos del 80 % de confianza, pregunta | Clasificador |
| 3. Obra | Si falta, la pregunta | Agente |
| 4. Rótulos | Cambia cada rótulo por el del archivo si se parece lo bastante; si no, pregunta | Qdrant |
| 5. Dudas | Pregunta los valores marcados con `?`, con la pista del archivo | Agente + regresión |
| 6. Revisión | Reglas eléctricas, cada error con su apartado de la normativa. Avisos del ML y del archivo | Código + RAG |
| 7. Preguntas | Cada pregunta del técnico va a su herramienta y se contesta citando la fuente | Qwen 4 con salida estructurada |
| 8. Guardar | Sin errores, el cuadro va al archivo | SQLite + Qdrant |
| 9. Datos y plano | Lista de material (CSV), datos (JSON) y plano unifilar | Código + motor de planos |

**La lectura de la foto, en corto:** Qwen 4 lee la foto y Gemini Decisions comprueba cada dato con una pregunta cerrada. Lo que confirma con un 90 % o más vale; lo que no, es una duda que el agente pregunta. Si quedan dudas, Qwen 4 vuelve a leer despacio una vez.

## Montarlo desde cero

Hace falta **Python 3.12**, [LM Studio](https://lmstudio.ai) con **Qwen 4 de 35B** (el modelo de texto y el que lee la foto; gráfica de 16 GB) y [Ollama](https://ollama.com) para los embeddings. Todo corre en local.

```bash
# 1. Modelos
#    LM Studio: cargar Qwen 4 de 35B y arrancar su servidor (puerto 1234)
ollama pull bge-m3

# 2. Entorno
python -m venv .venv
source .venv/bin/activate        # en Windows: .venv\Scripts\activate
pip install -r requirements.txt

# 3. Configuración (todo tiene valor por defecto)
cp .env.example .env             # en Windows: copy .env.example .env

# 4. Cargar el archivo y la normativa (unos 6 minutos)
python seed.py

# 5. Arrancar
python app.py                    # http://localhost:8000
```

<details>
<summary><b>Lo que no hace falta para arrancar</b> (revisor de la foto, plano, modelo ligero…)</summary>

| Para | Hace falta | En `.env` |
|---|---|---|
| Que el revisor compruebe la foto | Una clave de Gemini | `GEMINI_API_KEY` |
| Que la foto no salga del ordenador | Nada (lee solo el modelo local, sin revisor) | `VISION_NUBE=0` |
| Una gráfica de 6 GB | El modelo ligero: `ollama pull gemma3:4b` | `LLM_MODEL=gemma3:4b` |
| Dibujar el plano | El motor de planos de la oficina | `PLANOS_DIR` |
| Qdrant como servidor | `docker run -p 6333:6333 qdrant/qdrant` | `QDRANT_URL=http://localhost:6333` |

Sin nada de esto el agente funciona igual con la lectura en texto.

</details>

## Probarlo

En el chat de la web:

| Prueba | Qué escribir |
|---|---|
| **Pegar un boceto** | El contenido de cualquier fichero de [`bocetos/`](bocetos/) |
| **Dictarlo** | «Cuadro de garaje, general de 4x40, un diferencial de 2x40 de 30 mA con alumbrado 2x10 y emergencias 2x10» |
| **Preguntar la normativa** | «¿Con qué diferencial van los enchufes?» |
| **Subir una foto** | La foto de un boceto a mano |

![La aplicación web](docs/capturas/web_app.png)

## Reproducir los resultados

Todo con temperatura 0 y semilla 42 (`config.py`). Mis resultados están en [`ml/resultados/`](ml/resultados/) y [`evaluacion/resultados/`](evaluacion/resultados/).

| Qué | Comando | Tiempo |
|---|---|---|
| Clasificador del tipo | `python -m ml.entrenar_tipo` | 1 min |
| Regresión del interruptor general | `python -m ml.entrenar_iga` | 1 min |
| Embeddings y umbral de rótulos | `python -m evaluacion.comparar_rotulos` | 2 min |
| Troceo de la normativa | `python -m evaluacion.comparar_troceo` | 10 min |
| **Batería completa** | `python -m evaluacion.lanzar_bateria` | 10 min |
| Experimentos de prompting (con `LLM_MODEL=gemma3:4b`) | `python -m evaluacion.experimentos_prompting` | 30 min |
| Lectura de la foto (necesita las fotos, que no se suben) | `python -m evaluacion.medir_revisor` | 3 min |
| Pruebas de la lectura de la foto | `python -m unittest tests.test_vision` | 1 s |

Los scripts de `evaluacion/` y `seed.py` se lanzan de uno en uno y con la web parada: en modo local solo un proceso puede abrir la carpeta de Qdrant.

## Los datos

| Dónde | Qué es |
|---|---|
| `datos/planos.json`, `datos/cuadros.csv` | 532 cuadros sacados de planos reales en PDF (207 obras). Las obras van como «Obra 001», sin nombres ni direcciones |
| `base_conocimiento/` | 10 apuntes con la parte del REBT que afecta a estos cuadros y los criterios de la oficina |
| `evaluacion/*.json` | Las baterías de preguntas y escenarios, con su respuesta esperada |

Los PDF de los planos y las fotos de los bocetos no están en el repositorio: son de clientes.

## Estructura

<details>
<summary><b>Ver los ficheros</b></summary>

```text
agente.py          el agente: flujo, prompts, enrutado y memoria
herramientas.py    lo que usa el agente: los dos modelos de ML, la normativa y el archivo
vision.py          la foto: el lector, el revisor y la relectura
plano.py           pasa el cuadro al motor de planos y deja el cajetín propio
rag.py             Qdrant y embeddings
db.py              SQLite
troceo.py          troceo de la normativa
llm.py             llamadas al modelo de texto (LM Studio u Ollama)
seed.py            carga todo desde cero
app.py             web y API
config.py          configuración y umbrales medidos
ml/                lector de planos, dataset y entrenamiento
evaluacion/        baterías, comparaciones, experimentos y resultados
tests/             pruebas
docs/              informe, decisiones, medición y capturas
base_conocimiento/ normativa y criterios
bocetos/           lecturas de ejemplo
templates/         páginas de la web
```

</details>

## Lo que no va bien

- La lectura de la foto está medida con solo 4 bocetos de una obra.
- El revisor se confunde cuando hay varios rótulos parecidos en el mismo cuadro.
- Un rótulo se cambia mal sin avisar. Con el modelo ligero (gemma3:4b) además se cuela una pregunta trampa.
- El clasificador confunde cuadros comunes y generales.
- El plano siempre pinta el diferencial antes que sus circuitos.
- Los experimentos de prompting están hechos con gemma3:4b y no repetidos con Qwen 4.

---

<div align="center">

Daniel Alarcón · Máster de IA · 1.ª evaluación, diciembre de 2026<br>
Proyecto de evaluación: los datos salen de planos reales anonimizados y no es un producto.

</div>
