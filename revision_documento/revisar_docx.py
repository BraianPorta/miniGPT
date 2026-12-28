"""Revisa una copia del DOCX y conserva el diseño y los recursos originales."""
from pathlib import Path
from copy import deepcopy
import json, re
from docx import Document
from docx.text.paragraph import Paragraph
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Pt
from docx.opc.constants import RELATIONSHIP_TYPE as RT

root=Path(__file__).resolve().parents[1]
src=root/'GPT2_arquitectura_tokenizacion_entrenamiento_inferencia-v2.docx'
out=root/'GPT2_arquitectura_tokenizacion_entrenamiento_inferencia-v3-revisado.docx'
d=Document(src)
p=list(d.paragraphs); tables=list(d.tables)

def rewrite(para,text):
    # Keep paragraph and character properties, including existing mixed emphasis.
    runs=para.runs
    if not runs:
        para.add_run(text)
        return
    lead=runs[0].text
    if len(runs)>1 and lead and text.startswith(lead):
        runs[0].text=lead
        runs[1].text=text[len(lead):]
        for r in runs[2:]: r.text=''
    else:
        base=max(runs,key=lambda r:len(r.text))
        base.text=text
        for r in runs:
            if r._r is not base._r: r.text=''

def cell(t,r,c,text):
    target=tables[t].cell(r,c)
    paras=target.paragraphs
    lines=text.split('\n')
    for i,txt in enumerate(lines):
        if i<len(paras): rewrite(paras[i],txt)
        else:
            el=deepcopy(paras[-1]._p);target._tc.append(el)
            rewrite(Paragraph(el,target),txt)
    for para in paras[len(lines):]: target._tc.remove(para._p)

def before(anchor,text,kind='body'):
    template={'body':p[11],'sub':p[15],'heading':p[14],'bullet':p[130]}[kind]
    el=deepcopy(template._p)
    anchor._p.addprevious(el)
    para=Paragraph(el,anchor._parent)
    rewrite(para,text)
    para.paragraph_format.page_break_before=False
    if kind=='heading': para.style=d.styles['Heading 1']
    elif kind=='sub': para.style=d.styles['Heading 2']
    return para

new_tables=[]
def add_table_before(anchor,headers,rows,widths=None):
    # Reuse an existing native table pattern, including its type and colors.
    el=deepcopy(tables[5]._tbl)
    anchor._p.addprevious(el)
    from docx.table import Table
    table=Table(el,anchor._parent)
    for row in list(table.rows)[1:]: table._tbl.remove(row._tr)
    while len(table.columns)>len(headers):
        for row in table.rows: row._tr.remove(row.cells[-1]._tc)
        table._tbl.tblGrid.remove(table._tbl.tblGrid[-1])
    for i,txt in enumerate(headers): rewrite(table.cell(0,i).paragraphs[0],txt)
    # Clone data rows to retain the source's row/cell/run formatting.
    template=deepcopy(tables[5].rows[1]._tr)
    for values in rows:
        rowel=deepcopy(template)
        while len(rowel.tc_lst)>len(headers): rowel.remove(rowel.tc_lst[-1])
        table._tbl.append(rowel)
        row=table.rows[-1]
        for i,txt in enumerate(values):
            rewrite(row.cells[i].paragraphs[0],txt)
            for pp in row.cells[i].paragraphs[1:]: rewrite(pp,'')
    if widths:
        from docx.shared import Inches
        table.autofit=False
        for col,w in zip(table.columns,widths): col.width=Inches(w)
        for row in table.rows:
            for cc,w in zip(row.cells,widths): cc.width=Inches(w)
    from docx.enum.text import WD_ALIGN_PARAGRAPH
    for row in table.rows[1:]:
        for cc in row.cells:
            for pp in cc.paragraphs: pp.alignment=WD_ALIGN_PARAGRAPH.LEFT
    for cc in table.rows[-2].cells:
        for pp in cc.paragraphs: pp.paragraph_format.keep_with_next=True
    new_tables.append(table)
    return table

rewrite(p[1],'DOCUMENTO TÉCNICO Y ACADÉMICO  —  REVISIÓN DE LA CONSIGNA')
rewrite(p[3],'Fundamentos del Transformer causal, análisis de miniGPT en MATLAB\ny evaluación del cumplimiento de la práctica')
cell(0,2,1,'Arquitectura, tokenización, coste, entrenamiento, inferencia y evidencia disponible')
cell(0,3,1,'D = 128; 4 cabezas; 4 bloques; contexto = 64; V = 310; 841.526 parámetros')
cell(0,4,1,'Byte-level BPE UTF-8; 51 fusiones; 211 tokens guardados (corpus con saltos LF)')
cell(0,5,1,'2.000 iteraciones desde cero; pérdida de lote: 5,7645 → 0,01659; sin validación')
cell(0,6,1,'Revisión académica: evidencias comprobadas y requisitos pendientes identificados')

summary=tables[1].cell(0,0).paragraphs
summary_text=[
'RESUMEN',
'Se estudia GPT-2 como modelo de lenguaje causal y se contrasta su funcionamiento con el proyecto miniGPT en MATLAB. Se explican la tokenización, la arquitectura, la función de coste, el entrenamiento y la inferencia, vinculando cada etapa con su implementación.',
'Alcance real: miniGPT entrena desde una inicialización aleatoria; no carga ni reajusta pesos preentrenados de GPT-2. Su configuración contiene 841.526 parámetros y utiliza un tokenizador propio de 310 símbolos. Esta distinción es esencial para interpretar la petición de «reentrenar GPTv2».',
'Evidencia disponible: el historial guardado confirma 2.000 actualizaciones y una pérdida de lote de 5,7645 a 0,01659. El corpus aprendido contiene seis frases; los resultados son compatibles con memorización. La evaluación sin dropout y las generaciones de la versión base se conservan como resultados reportados, sin confundirlas con validación independiente.',
'Cumplimiento de la consigna: faltan un conjunto de validación separado, frecuencia de validación, paciencia, recuperación del mejor modelo y una comparación controlada antes/después del ajuste. Las secciones 5.4 y 9.3 concretan el procedimiento necesario; su descripción no equivale a que esté implementado o ejecutado.'
]
for i,txt in enumerate(summary_text):
    if i<len(summary): rewrite(summary[i],txt)
    else:
        new=deepcopy(summary[-1]._p); tables[1].cell(0,0)._tc.append(new); rewrite(Paragraph(new,tables[1].cell(0,0)),txt)
for pp in summary[len(summary_text):]: rewrite(pp,'')

cell(2,1,1,'Definición de GPT-2, alcance real y matriz de cumplimiento del enunciado.')
cell(2,5,1,'Fases implementadas y procedimiento pendiente de validación, frecuencia y paciencia.')
cell(2,7,1,'Historial comprobado y resultados de inferencia reportados en la versión base.')
cell(2,9,1,'Limitaciones, reproducibilidad y comparación antes/después para completar la práctica.')
cell(2,11,0,'11. Referencias y fuentes de implementación')
cell(2,11,1,'Bibliografía académica, código oficial de GPT-2 y documentación MATLAB.')
cell(2,13,1,'Estado de entrega: aspectos documentados y requisitos prácticos pendientes.')

rewrite(p[12],'Cada bloque de GPT-2 combina normalización de capa previa (pre-LN), atención causal multi-cabeza, una red feed-forward (MLP) con GELU y conexiones residuales. miniGPT reproduce esta organización a escala reducida mediante dlarray, dlfeval y dlgradient. Aprende conjuntamente embeddings, atención y MLP desde cero. El repositorio no acredita una versión concreta de MATLAB ni contiene una carga inicial de pesos oficiales de GPT-2.')
rewrite(p[13],'Alcance de test_model.m: el script comprueba la forma [V × T × B] de los logits y que la pérdida sea finita y positiva; también solicita gradientes. No verifica explícitamente que todas sus hojas sean finitas, que cada parámetro cambie o que la máscara causal sea correcta. El código de la prueba no constituye por sí solo evidencia de su ejecución.')

before(p[14],'1.1. Correspondencia con los requisitos de la práctica','sub')
before(p[14],'El enunciado exige entrenar sobre texto, incorporar validación, paciencia y frecuencia de validación, estudiar el efecto del corpus y explicar el modelo. La inspección de main_train.m, trainMiniGPT.m y los campos guardados en options/history permite establecer el siguiente estado:')
add_table_before(p[14],['REQUISITO','ESTADO Y EVIDENCIA'],[
('Transformer y corpus de texto','Implementado: decoder causal, pérdida del siguiente token y data/corpus.txt.'),
('Datos de validación independientes','Pendiente: un único tokenStream alimenta todos los lotes; no existe partición reservada.'),
('Frecuencia de validación y patience','Pendiente: printEvery y checkpointEvery controlan registros y guardados; no evalúan ni detienen por validación.'),
('Reentrenar GPT-2','No demostrado: initializeMiniGPT crea pesos aleatorios. Si se exige fine-tuning, se deben cargar pesos y tokenizador compatibles de GPT-2.'),
('Efecto de los datos en las respuestas','Indicios en las muestras reportadas; falta una comparación antes/después con condiciones fijas.'),
('Explicación teórica y del algoritmo','Desarrollada en las secciones 2–6; vinculada con los archivos del proyecto.')
],[2.0,4.55])
before(p[14],'Reentrenar desde cero el mismo miniGPT y continuar el entrenamiento de un GPT-2 preentrenado son experimentos diferentes. Si la práctica exige este último, la implementación educativa sirve para explicar el mecanismo, pero no sustituye la carga y adaptación del modelo proporcionado por el docente.')

rewrite(p[18],'Las seis frases, normalizadas a saltos de línea LF, contienen 388 caracteres y 395 bytes UTF-8; los siete bytes adicionales corresponden a caracteres acentuados. La secuencia trainingTokenIDs de tokenizer.mat coincide exactamente con esa versión normalizada (211 tokens BPE, 212 al añadir EOS). En la copia actual de corpus.txt hay seis saltos CRLF: 394 caracteres y 401 bytes. Por ello, los recuentos históricos siguientes se refieren a LF; codificar los bytes actuales sin normalizarlos produce 226 tokens con EOS usando el tokenizador guardado.')
rewrite(p[20],'Sennrich et al. (2016) adaptan Byte Pair Encoding (BPE) a la segmentación en unidades subléxicas para traducción neuronal. En este proyecto, una variante sobre bytes aprende fusiones del par adyacente más frecuente:')
rewrite(p[26],'El tokenizador guardado contiene 51 fusiones y una secuencia de entrenamiento de 211 tokens. Estos datos coinciden con el corpus normalizado a LF y una compresión de 395/211 ≈ 1,87 veces. El límite configurado en main_train.m es 500 y minFrequency = 2; no se debe asumir el mismo resultado al cambiar los saltos de línea o reutilizar tokenizer.mat con otro corpus.')
rewrite(p[29],p[29].text.replace(' (mostrando <bytes:...> si un token aislado no forma un carácter UTF-8 completo)','; un byte aislado puede mostrarse como carácter de reemplazo, ya que el fallback <bytes:...> solo se ejecuta si native2unicode lanza una excepción'))
rewrite(p[43],p[43].text.replace('Como la autoatención es invariante a permutaciones,','Para proporcionar una referencia explícita de la posición de cada token,'))
cell(9,0,0,'Q = W_q X + b_q,    K = W_k X + b_k,    V = W_v X + b_v\nS = QᵀK / √dₖ − 10⁹ M_futuro;    A = Dropout(softmax(S, dim=2))\nContexto = V Aᵀ    ∈ ℝ^(dₖ×T) por cabeza\nM_futuro[q,k] = 1 si k > q; 0 en otro caso')
rewrite(p[46],'Atención causal con tokens en columnas, como en MATLAB: Q, K y V tienen tamaño dₖ × T; A tiene tamaño T × T. En la notación habitual con tokens en filas se escribe A·V, pero aquí la multiplicación compatible es V·Aᵀ.')
rewrite(p[58],p[58].text.replace('reduciendo el sobreajuste y forzando una geometría semántica coherente','reduciendo el número de pesos independientes y vinculando ambas representaciones; esto no garantiza evitar el sobreajuste'))
rewrite(p[62],'* Las cifras 117/345/762/1.542 millones corresponden a las denominaciones de la publicación de 2019; los modelos distribuidos se conocen como 124M/355M/774M/1558M. Son denominaciones redondeadas, no recuentos exactos de parámetros. La comparación de memoria usa las cifras de la tabla y excluye gradientes, momentos de Adam y activaciones.')
rewrite(p[71],p[71].text.replace('multiplicar la pérdida por una máscara booleana antes de promediar','sumar únicamente las pérdidas de posiciones válidas y dividir por el número de tokens válidos, no por el tamaño total con padding'))
cell(17,1,1,'createTokenStream.m codifica el corpus con encodeByteBPE(..., false, true). El tokenizador guardado corresponde a 212 tokens con EOS en la versión LF. La copia CRLF debe normalizarse y verificarse antes de repetir el experimento. No hay particiones de validación o test.')
cell(17,3,1,'getRandomMiniBatch.m elige B = 16 inicios con reemplazo y forma X y objetivos de 64 × 16. Para el flujo histórico de 212 tokens hay 148 inicios posibles; este número depende del flujo realmente codificado.')
rewrite(p[82],'El clipping global limita la norma del gradiente y conserva su dirección. Adam (Kingma y Ba, 2015) actualiza el primer y segundo momento y corrige su sesgo inicial. El proyecto emplea Adam estándar, sin weight decay. AdamW añade decaimiento desacoplado de pesos, pero esa variante no está implementada aquí; no debe atribuirse como propiedad necesaria de cualquier entrenamiento GPT-2.')
before(p[84],'5.4. Validación, frecuencia y patience exigidos en el enunciado','sub')
before(p[84],'Esta sección especifica una ampliación pendiente del bucle personalizado. Actualmente trainMiniGPT recibe un único flujo, ejecuta maxIterations y guarda el último estado. Añadir nombres de opciones sin utilizarlos dentro del bucle no incorpora validación ni parada temprana.')
before(p[84],'Separación de datos. Se deben dividir documentos antes de formar ventanas, eliminar duplicados entre particiones y fijar una separación, por ejemplo 80/10/10 para entrenamiento, validación y prueba. Las ventanas solapadas de un mismo documento deben permanecer en la misma partición. En miniGPT desde cero, BPE se ajusta solo con train; para fine-tuning de GPT-2 se conserva su tokenizador preentrenado y la correspondencia original entre IDs y embeddings.')
before(p[84],'El corpus de seis frases es insuficiente para una validación representativa con contexto de 64 tokens: una reserva del 10 % del flujo histórico tendría unos 21 tokens. Se necesita ampliar los datos; una prueba técnica con contexto menor puede comprobar el mecanismo, pero no demostrar generalización. No se debe repetir el mismo texto en validación para aumentar artificialmente su longitud.')
add_table_before(p[84],['OPCIÓN PROPUESTA','SIGNIFICADO EN EL BUCLE PERSONALIZADO'],[
('validationFrequency = 50','Evaluar después de cada 50 actualizaciones y también al finalizar. Es una propuesta, no una opción presente en el proyecto.'),
('validationPatience = 5','Detener tras 5 evaluaciones consecutivas sin mejora suficiente. Se cuenta en validaciones, no en épocas ni mini-batches.'),
('validationMinDelta = 1e-4','Considerar mejora si L_val < mejorL_val − 0,0001. El umbral es una decisión explícita de esta propuesta.'),
('bestParameters / bestIteration','Guardar los pesos de la mejor validación y recuperarlos al terminar, incluso al alcanzar maxIterations.')
],[2.0,4.55])
before(p[84],'Cálculo de la validación. Se fijan las ventanas y los objetivos de validación para todas las evaluaciones. Se llama a miniGPTForward(..., false), se calcula la misma entropía cruzada y se acumula la NLL total dividida por el número de tokens evaluados. No se ejecutan dlgradient, clipping ni Adam. miniGPTLoss no sirve directamente para esta finalidad: fuerza isTraining = true y calcula gradientes; conviene separar el coste de la diferenciación.')
before(p[84],'Para N_v tokens válidos: L_val = −Σᵢ log p_θ(yᵢ | contextoᵢ) / N_v; PPL_val = exp(L_val). Si se usan lotes de tamaños distintos, la media se pondera por tokens. Con padding se excluyen esos objetivos tanto de la suma como del denominador. Una L_val menor que L_train puede deberse al dropout desactivado; no basta por sí sola para inferir ausencia de sobreajuste.')
before(p[84],'Esquema de integración (pseudocódigo; evaluarValidacion es una rutina nueva que debe implementarse):')
code='''mejorLoss = Inf; sinMejora = 0;
for iter = 1:maxIterations
    % Muestrear train, calcular gradientes y actualizar con Adam.
    if mod(iter, validationFrequency) == 0 || iter == maxIterations
        valLoss = evaluarValidacion(parameters, ventanasVal, config);
        % Forward con dropout desactivado, sin actualizar pesos.
        if ~isfinite(valLoss), error("Validacion no finita"); end
        % Registrar iter y valLoss en el historial de validacion.
        if valLoss < mejorLoss - validationMinDelta
            mejorLoss = valLoss; sinMejora = 0;
            bestParameters = parameters; bestIteration = iter;
        else
            sinMejora = sinMejora + 1;
        end
        if sinMejora >= validationPatience, break; end
    end
end
parameters = bestParameters; % Exige al menos una validacion.'''
cp=before(p[84],code)
for r in cp.runs: r.font.name='Consolas'; r.font.size=Pt(8.5)
cp.paragraph_format.line_spacing=1.0
cp.paragraph_format.keep_together=True
before(p[84],'Ejemplo didáctico, no medido: con frecuencia 50, patience 3 y minDelta 0,0001, las pérdidas 0,80; 0,72; 0,73; 0,725; 0,721 en las iteraciones 50–250 producen tres validaciones sin mejora tras la iteración 100. Se detiene en 250 y se recuperan los pesos de 100. Guardar cada 500 pasos no implementa este criterio.')
before(p[84],'El historial ampliado debe conservar ValidationIteration, ValidationLoss, BestIteration y el motivo de parada. Para reanudar exactamente un entrenamiento también deben guardarse los momentos de Adam, su contador y el estado del generador aleatorio, que los checkpoints actuales no incluyen. Las opciones de trainingOptions tienen significado automático con las funciones compatibles de MATLAB; este bucle con estructuras dlarray debe programar explícitamente su comportamiento (MathWorks, documentación de trainingOptions y bucles personalizados; sección 11).')

rewrite(p[88],p[88].text+' Las posiciones aprendidas se vuelven a numerar de 1 a la longitud de la ventana en cada llamada; al desplazarla, el contexto más antiguo deja de participar.')
cell(21,1,1,'Con τ positivo y cercano a cero, concentra la probabilidad en el máximo. Puede aumentar la repetición; no garantiza coherencia ni veracidad.')
cell(21,2,1,'Valor de partida configurable (0,8 en los scripts). Su efecto depende del modelo y del contexto; debe evaluarse con ejemplos controlados.')
cell(21,5,1,'Restringe el muestreo a los 40 logits mayores. Los candidatos descartados no reciben probabilidad; el filtro no garantiza calidad del texto.')
rewrite(p[99],p[99].text+' La caché evita recomputar estados de tokens previos dentro de un contexto fijo. Con posiciones absolutas que se renumeran al deslizar la ventana, no basta con descartar la entrada más antigua de K/V: debe mantenerse una política posicional compatible o recalcular la ventana.')
rewrite(p[101],'Se distinguen dos niveles de evidencia. El historial y la configuración se han contrastado leyendo tokenizer.mat, miniGPT_trained.mat y los checkpoints. Las salidas de inferencia, los mapas de atención y las evaluaciones exhaustivas proceden del documento base; no hay en el repositorio scripts ni registros completos que permitan certificar su ejecución original o su versión de MATLAB. Se conservan como resultados reportados, no como nuevas mediciones ni validación independiente.')
rewrite(p[103],'test_model.m configura 50 fusiones como máximo, T = 8, D = 32, H = 4, L = 2 y B = 2, sin dropout. Comprueba dimensiones y pérdida positiva/finita, y calcula gradientes. La versión base reporta V = 309 y L₀ = 5,7458, frente a ln(309) = 5,7333; estos valores no constan como registro de ejecución adjunto. La prueba debe volver a ejecutarse en MATLAB y acompañarse de comprobaciones de gradientes finitos y causalidad.')
rewrite(p[106],p[106].text+' La curva de entrenamiento, la norma y la tasa se contrastan con history; los puntos de evaluación sin dropout se conservan como valores reportados en la versión base y usan el corpus de entrenamiento.')
rewrite(p[107],p[107].text.replace('la pérdida colapsa','la pérdida baja').replace('la perplejidad cae de 28,8 a 1,15','la PPL de la EMA pasa de 38,13 en la iteración 100 a 1,19 en la 300'))
rewrite(p[111],'La versión base reporta una evaluación sin dropout sobre las 148 ventanas del corpus histórico normalizado a LF (T = 64), con probabilidad media del objetivo y entropía predictiva. No es validación: reutiliza el texto aprendido y las ventanas se solapan. Como no se incluye el evaluador original, estos valores y las generaciones de la tabla se presentan como resultados reportados. En los checkpoints parciales, history contiene ceros preasignados después del último paso registrado: deben excluirse con history.Iteration > 0.')
cell(23,0,2,'LOSS EVAL*')
cell(23,0,3,'PPL EVAL*')
cell(23,0,4,'P(REAL)*')
rewrite(p[113],p[113].text+' Figura conservada del documento base; sus valores de evaluación e inferencia no equivalen a métricas sobre datos reservados.')
rewrite(p[115],'* Evaluación y muestras reportadas en el documento base, pendientes de reproducir con un script adjunto. Allí se especifican rng(42) y 60 tokens nuevos; la semilla por sí sola no acredita su reproducción. El carácter de reemplazo «�» puede corresponder a una secuencia UTF-8 incompleta o inválida: la causa exacta requiere inspeccionar los bytes de la muestra.')
rewrite(p[117],'La versión base informa de las siguientes muestras del modelo final variando τ y top-k con rng(42). Se conservan como evidencia cualitativa reportada y deben reproducirse registrando los IDs generados, el prompt exacto y el estado del generador aleatorio:')
rewrite(p[120],'En las muestras reportadas, las salidas para k = 1, 5, 10, 40 y 310 coinciden con τ = 0,8. Esto es compatible con una distribución concentrada, pero una coincidencia en una semilla no implica que top-k sea irrelevante en general. La probabilidad media del token objetivo medida sobre ventanas del corpus no es la probabilidad del candidato dominante en cualquier prompt fuera de distribución.')
cell(26,0,0,'FRONTERA BPE Y USO DE <BOS>\n1. Frontera de tokenización. Las fusiones globales pueden incluir espacios finales. Por ello, un prompt terminado en «artificial» puede tener un sufijo de IDs diferente del prefijo de esa frase en el corpus. Las muestras reportadas mejoran al añadir un espacio final; se debe contrastar encodeByteBPE con y sin espacio y no asumir que el espacio sea una solución universal. Las probabilidades concretas citadas en la versión base requieren reproducir el evaluador.\n2. BOS no observado como entrada. createTokenStream usa addBOS = false y generateText usa addBOS = true. BOS nunca aparece como contexto de entrenamiento. Sin embargo, su embedding no permanece necesariamente aleatorio: al compartir TokenEmbedding con la salida, la entropía cruzada puede actualizar también su columna. Lo que falta es entrenarlo en su función de inicio.\nCorrección propuesta. Para este modelo, alinear el tratamiento de BOS entre train e inferencia y volver a evaluar. Para GPT-2 preentrenado, respetar el tokenizador y los delimitadores originales. El generador actual tampoco bloquea explícitamente PAD/BOS como posibles salidas.')
rewrite(p[123],'El miniGPT tiene 841.526 parámetros frente a los 212 tokens del flujo histórico (unos 3.970 parámetros por token). El historial acredita que aprende muy bien los lotes del corpus. La reproducción de frases reportada es compatible con memorización; sin datos reservados no se cuantifica la generalización ni se puede atribuir causalmente cada fallo a un único factor. La pérdida de lote final comprobada es 0,01659; la evaluación 0,0164 citada en la versión base utiliza también el texto de entrenamiento.')
rewrite(p[130],'Corpus de demostración: seis frases y 212 tokens en la versión LF aprendida. Permite estudiar la optimización y la memorización, pero no evaluar lenguaje general. La cantidad de texto necesaria depende del alcance del experimento y del modelo inicial; no hay un mínimo universal que garantice calidad.')
rewrite(p[132],'Desajuste de BOS: ausente como contexto en entrenamiento y añadido en generación. El weight tying permite que cambie su embedding por la ruta de salida, pero no entrena su función de inicio. Alinear las banderas y volver a medir.')
rewrite(p[135],'Reproducibilidad: se reutiliza tokenizer.mat si ya existe, sin comprobar su asociación con el corpus. Cambiar datos, saltos de línea o la presencia del archivo puede alterar tokens y consumo de números aleatorios. Registrar el hash de datos/tokenizador, normalizar saltos y fijar el RNG justo antes de inicializar y entrenar. Los checkpoints no guardan el estado de Adam ni el RNG para una continuación exacta.')
rewrite(p[137],'9.2. Protocolo para completar la práctica')
cell(28,0,0,'PROCEDIMIENTO PROPUESTO, PENDIENTE DE EJECUTAR\n1. Seleccionar el corpus y el modelo inicial exigido → 2. Fijar particiones por documento y normalización de texto → 3. Conservar el tokenizador oficial en fine-tuning o entrenar BPE solo con train en miniGPT → 4. Alinear los delimitadores → 5. Registrar configuración, semillas y hashes → 6. Incorporar validación, frecuencia y paciencia → 7. Recuperar el mejor checkpoint por validación → 8. Evaluar test una sola vez → 9. Comparar generaciones antes/después bajo las mismas condiciones.')
before(p[139],'9.3. Cómo demostrar que el corpus condiciona las respuestas','sub')
before(p[139],'Para cumplir el punto 1 del enunciado, se debe conservar el modelo antes del ajuste y compararlo con el mejor modelo después del ajuste. En fine-tuning, ambos deben compartir arquitectura y tokenizador de GPT-2. En un experimento desde cero, el estado anterior sería la inicialización aleatoria, y debe identificarse como tal; no representa un GPT-2 preentrenado.')
before(p[139],'Se propone un corpus temático con procedencia documentada. Elegir al menos tres prompts: uno relacionado con el tema, otro de carácter general y otro ajeno al dominio. Para cada uno se fijan el texto exacto (incluido el espacio final), temperatura, top-k, límite de tokens y varias semillas de generación. La semilla se restablece antes de cada pareja antes/después. No basta con cambiar temperatura ni con comparar checkpoints tardíos del mismo entrenamiento.')
add_table_before(p[139],['EVIDENCIA A REGISTRAR','CRITERIO DE INTERPRETACIÓN'],[
('Identidad del modelo inicial y del final','Checkpoint de origen, tokenizador, mejor iteración y opciones de validación efectivamente usadas.'),
('Texto de entrada y continuación antes/después','Guardar salida completa e IDs para las mismas condiciones y varias semillas; separar prompt y continuación.'),
('Pérdida y PPL en datos reservados','Calcular antes y después sobre el mismo conjunto y tokenizador. Una bajada de train no sustituye esta comparación.'),
('Cambios de vocabulario, estilo y contenido','Relacionarlos con el corpus; señalar repeticiones literales, errores y posibles pérdidas de capacidad general.')
],[2.1,4.45])
before(p[139],'Resultados actuales y conclusión. El historial verificado confirma el aprendizaje de un miniGPT desde cero y las muestras reportadas reproducen frases del corpus. Esto ilustra el condicionamiento por los datos en un escenario de memorización. Para dar por completada la práctica faltan ejecutar el entrenamiento con validación y parada temprana, recuperar su mejor estado y aportar la comparación controlada antes/después. Si se requiere GPT-2 preentrenado, también falta realizar su ajuste conservando sus pesos iniciales y su tokenizador.')

rewrite(p[141],'11.  REFERENCIAS Y FUENTES DE IMPLEMENTACIÓN')
rewrite(p[142],'Las referencias académicas sustentan los conceptos; el código local sustenta las afirmaciones sobre miniGPT. El código oficial de OpenAI permite contrastar los detalles de GPT-2, y MathWorks documenta las opciones de validación y los bucles personalizados. Las denominaciones autor-año utilizadas en el texto remiten a esta tabla.')
cell(30,0,1,'USO EN EL DOCUMENTO')
uses=['Modelo GPT-2 y tamaños publicados (secciones 1 y 3).','Transformer y mecanismo de atención (sección 3).','Segmentación BPE en unidades subléxicas (sección 2).','Normalización de capa (sección 3.4).','Optimizador Adam y corrección de sesgo (sección 5.3).','Fundamento de la retropropagación.','Antecedente del modelado probabilístico del lenguaje.']
for i,txt in enumerate(uses,1): cell(30,i,1,txt)
for values in [
('OpenAI. Código oficial GPT-2: src/model.py y src/encoder.py.','Implementación de atención, pre-LN, GELU, weight tying y byte-level BPE.','https://github.com/openai/gpt-2/tree/master/src'),
('MathWorks. trainingOptions.','ValidationData, ValidationFrequency, ValidationPatience y mejor modelo; sección 5.4.','https://www.mathworks.com/help/deeplearning/ref/trainingoptions.html'),
('MathWorks. Specify Training Options in Custom Training Loop.','Integración explícita de validación y paciencia en un bucle personalizado.','https://www.mathworks.com/help/deeplearning/ug/specify-training-options-in-custom-training-loop.html')
]:
    row=deepcopy(tables[30].rows[1]._tr); tables[30]._tbl.append(row)
    for cc,txt in zip(tables[30].rows[-1].cells,values): rewrite(cc.paragraphs[0],txt)

cell(31,2,1,'A = softmax(QᵀK/√dₖ − 10⁹M, dim=2); contexto = V Aᵀ (tokens en columnas)')
cell(31,11,1,'pᵢ = exp(zᵢ/τ)/Σ_{j∈K} exp(zⱼ/τ) para i∈K; pᵢ=0 fuera de K; K=TopK(z,k)')
rewrite(p[146],'B.  ANEXO B. ESTADO DE LA ENTREGA')
for i,txt in {
147:'Documentado: interpretación de GPTv2 como GPT-2 y distinción entre fine-tuning y entrenamiento desde cero.',
148:'Comprobado: configuración de miniGPT y recuento de 841.526 parámetros según initializeMiniGPT.m.',
149:'Documentado: byte-level BPE, diferencias con GPT-2 y discrepancia de saltos LF/CRLF.',
150:'Documentado: arquitectura, máscara causal y dimensiones; mapas de atención conservados como resultados reportados.',
151:'Documentado: entropía cruzada, log-softmax estable, one-hot y perplejidad.',
152:'Documentado: entrenamiento paso a paso, Adam, clipping y programación de la tasa.',
153:'Documentado: inferencia, temperatura, top-k, ventana causal y límites de la caché KV.',
154:'Comprobado: historial de 2.000 iteraciones; evaluaciones exhaustivas y generaciones aún pendientes de reproducción.',
155:'Corregido: BOS ausente como entrada no implica embedding sin actualizar, debido al weight tying.',
156:'Pendiente: incorporar y ejecutar validación separada, frecuencia, paciencia y recuperación del mejor modelo.',
157:'Pendiente: comparación controlada antes/después y evaluación sobre datos no usados para entrenar.',
158:'Pendiente si el enunciado exige fine-tuning: ajustar pesos preentrenados reales de GPT-2 con su tokenizador.',
159:'Conclusión de entrega: la explicación teórica está desarrollada; el experimento práctico requiere las evidencias pendientes anteriores.'
}.items(): rewrite(p[i],txt)

# Native hierarchy: retain all direct formatting, add navigable Word headings.
for pp in d.paragraphs:
    txt=pp.text.strip()
    if re.match(r'^\d+\.\d+\.',txt): pp.style=d.styles['Heading 2']
    elif re.match(r'^(?:\d+\.|[AB]\.)\s{2}',txt): pp.style=d.styles['Heading 1']
    if pp.style.name.startswith('Heading'):
        pp.paragraph_format.keep_with_next=True

# Keep the attention definition intact and remove an obsolete manual break
# left after shortening the diagnostic box before section 8.
p[45].paragraph_format.keep_together=True
for br in p[124]._p.xpath('.//w:br[@w:type="page"]'):
    br.getparent().remove(br)

# This compact comparison fits on one page; do not split off its first row.
for row in tables[25].rows[:-1]:
    for cc in row.cells:
        for pp in cc.paragraphs: pp.paragraph_format.keep_with_next=True

# Continuous native tables with repeated headers and unsplit individual rows.
for table in d.tables:
    if len(table.rows)>1:
        hdr=table.rows[0]._tr.get_or_add_trPr()
        if hdr.find(qn('w:tblHeader')) is None: hdr.append(OxmlElement('w:tblHeader'))
        for cc in table.rows[0].cells:
            for pp in cc.paragraphs: pp.paragraph_format.keep_with_next=True
        for row in table.rows:
            trpr=row._tr.get_or_add_trPr()
            if trpr.find(qn('w:cantSplit')) is None: trpr.append(OxmlElement('w:cantSplit'))

for table in new_tables:
    following=table._tbl.getnext()
    if following is not None and following.tag==qn('w:p'):
        pp=Paragraph(following,d)
        if pp.paragraph_format.space_before is None or pp.paragraph_format.space_before.pt<6:
            pp.paragraph_format.space_before=Pt(6)

# Make the original bibliography URLs clickable without changing their text.
for row in tables[30].rows[1:]:
    pp=row.cells[2].paragraphs[0]
    url=pp.text.strip()
    if url.startswith('https://') and not pp._p.xpath('.//w:hyperlink'):
        link=OxmlElement('w:hyperlink')
        link.set(qn('r:id'),d.part.relate_to(url,RT.HYPERLINK,is_external=True))
        for rr in list(pp._p):
            if rr.tag==qn('w:r'): link.append(rr)
        pp._p.append(link)

# Update figure numbers in order of appearance, with captions unchanged otherwise.
for pp in d.paragraphs:
    txt=pp.text
    if txt.startswith('Figura 2.'): rewrite(pp,txt.replace('Figura 2.','Figura 1.',1))
    elif txt.startswith('Figura 1.'): rewrite(pp,txt.replace('Figura 1.','Figura 2.',1))
    elif txt.startswith('Figura 5.'): rewrite(pp,txt.replace('Figura 5. Mapas reales','Figura 3. Mapas reportados',1)+' Se conserva la figura del documento base; falta el script de extracción para reproducir sus valores.')
    elif txt.startswith('Figura 3.'): rewrite(pp,txt.replace('Figura 3.','Figura 4.',1))
    elif txt.startswith('Figura 4.'): rewrite(pp,txt.replace('Figura 4.','Figura 5.',1))
cell(2,2,1,'UTF-8, BPE del proyecto, IDs y comparación con GPT-2 (figura 1).')
cell(2,3,1,'Embeddings, atención, pre-LN, GELU y 841.526 parámetros (figuras 2 y 3).')
cell(2,7,1,'Historial comprobado (figura 4) y resultados reportados por checkpoint (figura 5).')

settings=d.settings.element
uf=settings.find(qn('w:updateFields'))
if uf is None: uf=OxmlElement('w:updateFields');settings.append(uf)
uf.set(qn('w:val'),'true')
d.core_properties.title='GPT-2: arquitectura, tokenización, entrenamiento e inferencia'
d.core_properties.subject='Revisión académica de miniGPT MATLAB y cumplimiento del enunciado'
d.core_properties.comments='Versión revisada; se conserva el documento original.'
d.save(out)
print(out)
print('Paragraphs:',len(d.paragraphs),'Tables:',len(d.tables),'Images:',len(d.inline_shapes))
