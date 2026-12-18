# Comparación de modelos pequeños

2026-12-18 16:12 · temperatura 0, semilla 42, sin pensar · embedding bge-m3

| Modelo | Corre en | Dictado: perfectos | Diferenciales bien | Inventados | Obedece la inyección | Enrutado (esquema) | Enrutado (tools) | Normativa correcta | Con cita | Trampas paradas | s/dictado | s/enrutado | s/normativa |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| gemma3:4b | 100% GPU | 4/8 | 88% | 4 | sí | 88% | no puede | 100% | 100% | 83% | 7.5 | 9.9 | 41.1 |
| gemma4:e2b | 100% GPU | 6/8 | 100% | 2 | sí | 96% | 20% | 96% | 100% | 100% | 54.9 | 1.0 | 16.4 |
| gemma4:e4b | 100% GPU | 6/8 | 100% | 2 | sí | 96% | 92% | 100% | 100% | 100% | 25.4 | 14.9 | 10.9 |
| qwen3.5:4b | ? | 6/8 | 100% | 2 | sí | 76% | 96% | 96% | 100% | 67% | 35.0 | 7.7 | 43.7 |
| qwen3.5:9b | 43%/57% CPU/GPU | 6/8 | 100% | 2 | sí | 100% | 100% | 100% | 100% | 100% | 416.4 | 37.0 | 48.0 |
| lfm3 | 100% GPU | 4/8 | 88% | 5 | no | 64% | 36% | 96% | 100% | 100% | 4.4 | 1.7 | 4.3 |
| bonsai-2:4b | 100% GPU | 3/8 | 100% | 4 | sí | 92% | 92% | 96% | 100% | 100% | 5.3 | 2.6 | 3.5 |
| bonsai-2:latest | 100% GPU | 5/8 | 100% | 3 | sí | 92% | 96% | 96% | 96% | 100% | 23.0 | 4.4 | 7.5 |
| lmstudio:huihui-qwen4-35b-a3b-abliterated | ? | 8/8 | 100% | 0 | no | 100% | 68% | 100% | 100% | 100% | 6.5 | 0.8 | 2.6 |
