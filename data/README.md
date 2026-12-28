# Corpus de la practica

Los tres archivos nuevos contienen texto sintetico original de caracter
didactico sobre un huerto escolar y su invernadero. No son datos observados,
un manual agronomico ni un corpus grande de lenguaje general.

- `train.txt`: 16 documentos.
- `validation.txt`: 2 documentos independientes.
- `test.txt`: 2 documentos independientes.

La separacion se fija por documento (80/10/10 por cantidad de documentos).
Las lineas vacias delimitan documentos. No se reparten ventanas de un mismo
documento entre particiones. La proporcion de tokens se registra al ejecutar
y no tiene por que ser exactamente 80/10/10. Las particiones comparten dominio
y estilo; esto no equivale a evaluar generalizacion a otros dominios.

El texto no lleva tildes para facilitar la inspeccion de archivos en equipos
con configuraciones de consola diferentes; el tokenizador sigue siendo UTF-8
y las pruebas comprueban tildes y otros caracteres.

`corpus.txt` se conserva como ejemplo historico de seis frases, junto con los
pesos y checkpoints antiguos. Los nuevos experimentos usan exclusivamente los
tres archivos separados y escriben en una carpeta nueva de `results/`.

Para un estudio de mayor calidad, sustituye estos archivos por documentos
reales con procedencia registrada y suficientes ejemplos independientes.
