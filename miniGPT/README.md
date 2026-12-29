# miniGPT en MATLAB

Implementación educativa de un modelo de lenguaje autoregresivo inspirado en
GPT-2, programado con operaciones `dlarray`. Los modelos se entrenan desde cero.
El experimento principal compara dos corpus para observar cómo los datos
condicionan las generaciones e incorpora validación, frecuencia de validación
y parada temprana con `patience`.

## Requisitos

- MATLAB con Deep Learning Toolbox.
- Una versión que admita `dlarray`, `dlgradient`, `dlfeval`, `pagemtimes` y
  estructuras de valores diferenciables.
- La ejecución incluida en el entregable se realizó en MATLAB R2026a.

## Reproducir el experimento A/B

Abre la carpeta `miniGPT` como carpeta actual de MATLAB. Conserva los corpus
incluidos para reproducir el experimento descrito en la memoria.

### Archivos utilizados

| Archivo | Función |
| --- | --- |
| `data/corpus_A_ia.txt` | Corpus A: inteligencia artificial y Transformers. |
| `data/corpus_B_naturaleza.txt` | Corpus B: naturaleza, clima y ecosistemas. |
| `run_corpus_comparison.m` | Divide los datos, entrena ambos modelos y guarda historiales y generaciones. |
| `evaluate_corpus_conditioning.m` | Evalúa ambos modelos en los dos dominios y calcula los recuentos léxicos de sus continuaciones. |
| `training/trainMiniGPT.m` | Bucle de entrenamiento con validación, `patience` y restauración de los mejores pesos. |
| `training/evaluateValidationLoss.m` | Pérdida de validación con ventanas deterministas y sin dropout. |

Las carpetas `tokenizer/`, `model/`, `training/` y `generation/` deben permanecer
junto a estas funciones. Las funciones principales añaden sus rutas automáticamente.

### Comandos, en orden

La prueba estructural es opcional y comprueba dimensiones del forward, pérdida
finita y cálculo de gradientes:

```matlab
test_model
```

Para repetir el entrenamiento A/B y después calcular sus métricas:

```matlab
run_corpus_comparison;
metrics = evaluate_corpus_conditioning;
```

`run_corpus_comparison` entrena desde cero dos modelos con la misma inicialización
(`rng(42,"twister")`), arquitectura e hiperparámetros. Cada corpus se divide por
líneas en 80% entrenamiento y 20% validación: 35 y 9 líneas, respectivamente.
Se utiliza un tokenizador común de 250 fusiones BPE, entrenado exclusivamente
con los textos de entrenamiento A y B.

La configuración del experimento es:

- Contexto de 64 tokens, dimensión 128, 4 cabezas, 4 bloques y MLP de 512.
- Mini-batches de 16 ventanas y un máximo de 1.200 iteraciones por modelo.
- Validación en la iteración 1, cada 25 iteraciones y al alcanzar el máximo,
  sobre una muestra fija de hasta 64 ventanas.
- `validationPatience = 6`: seis evaluaciones consecutivas sin mejora activan
  la parada temprana. Al finalizar se restauran los mejores pesos de validación.
- Tres prompts comunes, temperaturas 0,8 y 1,0, top-k 40 y hasta 55 tokens
  nuevos, con semillas fijas: 12 salidas en total, seis por modelo.

La ejecución actualiza los archivos de `experiments/corpus_comparison/`.

### Resultados generados

Todos los archivos siguientes se guardan en `experiments/corpus_comparison/`:

| Archivo | Contenido |
| --- | --- |
| `tokenizer_comun.mat` | Tokenizador compartido por los modelos A y B. |
| `comparison_results.mat` | Estructura `results`: mejores pesos de ambos modelos, historiales, tokenizador, configuración, opciones y generaciones. |
| `modelA_history.csv`, `modelB_history.csv` | Pérdida de entrenamiento, norma del gradiente y tasa de aprendizaje por iteración. |
| `modelA_val_history.csv`, `modelB_val_history.csv` | Iteración, pérdida y perplejidad de cada evaluación de validación. |
| `generations.csv` | Las 12 salidas con modelo, prompt, temperatura y texto completo; los saltos de línea se sustituyen por espacios. |
| `conditioning_metrics.csv` | Evaluación cruzada: pérdidas con 64 ventanas y con todas las ventanas, perplejidad completa y recuentos de raíces por dominio. Lo genera `evaluate_corpus_conditioning`. |

Los checkpoints periódicos se escriben en la subcarpeta `checkpoints/` cada
500 iteraciones, si se alcanza ese intervalo. En la ejecución de la memoria,
la parada se produce antes: A en la iteración 400 y B en la 375. Los mejores
pesos, de las iteraciones 250 y 225, están en `comparison_results.mat`.

### Reevaluar los resultados incluidos sin volver a entrenar

Si ya existe `experiments/corpus_comparison/comparison_results.mat`, ejecuta:

```matlab
metrics = evaluate_corpus_conditioning;
```

Esta función reconstruye las particiones con la semilla original, evalúa cada
modelo tanto en IA como en naturaleza y compara 64 ventanas con todas las
ventanas de validación (236 en A y 240 en B). También analiza las generaciones
guardadas, excluyendo el prompt. Muestra los resultados por consola, devuelve
la estructura `metrics` y actualiza `conditioning_metrics.csv`.

Para que esta reevaluación corresponda a los modelos guardados, conserva los
dos archivos de corpus utilizados en su entrenamiento.

## Entrenamiento y generación de un solo modelo

`main_train.m` es una ejecución independiente del experimento A/B. Por defecto
utiliza `data/corpus_A_ia.txt`; para usar otro corpus UTF-8, modifica la variable
`corpusFile` de ese script. Ejecuta:

```matlab
main_train
```

Guarda `tokenizer.mat` y `miniGPT_trained.mat` en la raíz, y checkpoints
periódicos en `checkpoints/` si se alcanza el intervalo configurado. También
muestra una generación y la curva de entrenamiento y validación.

Para generar con ese modelo:

```matlab
main_generate
```

Modifica `prompt`, `temperature` y `topK` en `main_generate.m`. Este script carga
`miniGPT_trained.mat`; los modelos del experimento A/B se guardan por separado
en `experiments/corpus_comparison/comparison_results.mat`.

## Arquitectura

1. Tokenizador BPE byte-level.
2. Embeddings de token y posición aprendidos.
3. Bloques Transformer pre-LayerNorm con atención causal multi-cabeza.
4. MLP con GELU, conexiones residuales y dropout.
5. Weight tying entre embedding y proyección de salida.
6. Entropía cruzada del siguiente token.
7. Adam, warm-up, decaimiento coseno y gradient clipping.

No utiliza Word2Vec. Todos los parámetros se aprenden conjuntamente.

## Alcance

Los corpus pequeños permiten demostrar el condicionamiento temático, detectar
el sobreajuste y comprobar la validación y la parada temprana. Las generaciones
presentan baja fluidez y fragmentación léxica; no constituyen una evaluación
lingüística amplia.

El one-hot de la función de pérdida y la codificación completa en memoria
priorizan la claridad y deberán optimizarse para vocabularios y corpus grandes.
El coste de atención crece de forma cuadrática con la longitud del contexto.
