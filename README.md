# miniGPT en MATLAB

Implementación educativa de un modelo de lenguaje autoregresivo inspirado en
GPT-2, programado con operaciones `dlarray`.

## Requisitos

- MATLAB
- Deep Learning Toolbox
- Una versión moderna que admita `dlarray`, `dlgradient`, `dlfeval`,
  `pagemtimes` y estructuras de valores diferenciables.

## Arquitectura

1. Tokenizador BPE byte-level.
2. Embeddings de token entrenables.
3. Embeddings posicionales aprendidos.
4. Bloques Transformer pre-LayerNorm.
5. Atención causal multi-cabeza.
6. MLP con GELU.
7. Conexiones residuales y dropout.
8. Weight tying entre embedding y proyección de salida.
9. Entropía cruzada del siguiente token.
10. Adam, warm-up, decaimiento coseno y gradient clipping.

No utiliza Word2Vec. Todos los parámetros se aprenden conjuntamente.

## Prueba rápida

Ejecuta:

```matlab
test_model
```

Comprueba las dimensiones del forward y que la pérdida y los gradientes pueden
calcularse.

## Entrenamiento

Sustituye `data/corpus.txt` por un corpus UTF-8 suficientemente grande y ejecuta:

```matlab
main_train
```

El script guarda:

- `tokenizer.mat`
- `miniGPT_trained.mat`
- checkpoints periódicos en `checkpoints/`

## Generación

Tras entrenar:

```matlab
main_generate
```

Modifica `prompt`, `temperature` y `topK` en el script.

## Configuración inicial recomendada

```matlab
config.contextSize = 64;
config.embeddingDim = 128;
config.numHeads = 4;
config.numLayers = 4;
config.hiddenDim = 512;
```

Para depurar en CPU, reduce a:

```matlab
config.contextSize = 32;
config.embeddingDim = 64;
config.numHeads = 4;
config.numLayers = 2;
config.hiddenDim = 256;
options.miniBatchSize = 4;
```

## Advertencias

El corpus de ejemplo es demasiado pequeño para producir lenguaje útil.
Solo sirve para comprobar que el programa se ejecuta y que la pérdida puede
descender.

Este proyecto prioriza claridad. El one-hot de la función de pérdida y la
codificación completa en memoria deberán optimizarse para vocabularios y
corpus grandes.

La atención cuesta O(T^2), por lo que duplicar el contexto incrementa mucho
la memoria utilizada.
