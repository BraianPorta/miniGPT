function run_corpus_comparison()
%RUN_CORPUS_COMPARISON Reentrena desde cero dos miniGPT identicos con
%corpora distintos, particion train/validacion (80/20), frecuencia de
%validacion y parada temprana (patience).

projectRoot = fileparts(mfilename("fullpath"));
addpath(fullfile(projectRoot, "tokenizer"));
addpath(fullfile(projectRoot, "model"));
addpath(fullfile(projectRoot, "training"));
addpath(fullfile(projectRoot, "generation"));

corpusAFile = fullfile(projectRoot, "data", "corpus_A_ia.txt");
corpusBFile = fullfile(projectRoot, "data", "corpus_B_naturaleza.txt");

resultFolder = fullfile(projectRoot, "experiments", "corpus_comparison");
if ~isfolder(resultFolder)
    mkdir(resultFolder);
end

%% 1. Particion 80/20 (train / validacion) por lineas en ambos corpus
rng(42, "twister");
[trainTextA, valTextA, nLinesA_tr, nLinesA_va] = splitCorpusLines(corpusAFile, 0.80);
rng(42, "twister");
[trainTextB, valTextB, nLinesB_tr, nLinesB_va] = splitCorpusLines(corpusBFile, 0.80);

% Tokenizador comun entrenado SOLO con los conjuntos de entrenamiento (sin fuga)
commonTrainFile = fullfile(resultFolder, "_common_train_tmp.txt");
fid = fopen(commonTrainFile, "w", "n", "UTF-8");
fwrite(fid, char(trainTextA + trainTextB), "char");
fclose(fid);

tokenizer = trainByteBPE(commonTrainFile, 250, 2);
delete(commonTrainFile);

tokenizerFile = fullfile(resultFolder, "tokenizer_comun.mat");
save(tokenizerFile, "tokenizer");

%% 2. Configuracion identica para ambos modelos
config.vocabSize = tokenizer.vocabSize;
config.contextSize = 64;
config.embeddingDim = 128;
config.numHeads = 4;
config.numLayers = 4;
config.hiddenDim = 512;
config.dropout = 0.10;
config.attentionDropout = 0.10;

options.maxIterations = 1200;
options.miniBatchSize = 16;
options.learningRate = 3e-4;
options.minimumLearningRate = 3e-5;
options.warmupIterations = 80;
options.beta1 = 0.9;
options.beta2 = 0.95;
options.epsilon = 1e-8;
options.gradientClip = 1.0;
options.printEvery = 25;
options.checkpointEvery = 500;
options.validationFrequency = 25;
options.validationPatience = 6;
options.validationMaxWindows = 64;
options.checkpointFolder = fullfile(resultFolder, "checkpoints");
if ~isfolder(options.checkpointFolder)
    mkdir(options.checkpointFolder);
end

%% 3. Codificacion de flujos train / validacion
trainStreamA = encodeByteBPE(trainTextA, tokenizer, false, true);
valStreamA   = encodeByteBPE(valTextA, tokenizer, false, true);
trainStreamB = encodeByteBPE(trainTextB, tokenizer, false, true);
valStreamB   = encodeByteBPE(valTextB, tokenizer, false, true);

fprintf("Corpus A (IA):         %d/%d lineas | train %d tok | val %d tok\n", ...
    nLinesA_tr, nLinesA_va, numel(trainStreamA), numel(valStreamA));
fprintf("Corpus B (Naturaleza): %d/%d lineas | train %d tok | val %d tok\n", ...
    nLinesB_tr, nLinesB_va, numel(trainStreamB), numel(valStreamB));

%% 4. Prompts y muestreo comunes
prompts = ["La inteligencia artificial "; "Un modelo de lenguaje "; "La naturaleza "];
temperatures = [0.8 1.0];
topK = 40;
maximumNewTokens = 55;

results = struct;
for modelIndex = 1:2
    rng(42, "twister");
    parameters = initializeMiniGPT(config);
    if modelIndex == 1
        corpusName = "Corpus A: inteligencia artificial";
        trStream = trainStreamA;
        vaStream = valStreamA;
        corpusFile = corpusAFile;
        tag = "A";
        nTrL = nLinesA_tr; nVaL = nLinesA_va;
    else
        corpusName = "Corpus B: naturaleza y clima";
        trStream = trainStreamB;
        vaStream = valStreamB;
        corpusFile = corpusBFile;
        tag = "B";
        nTrL = nLinesB_tr; nVaL = nLinesB_va;
    end

    fprintf("\n=== %s ===\n", corpusName);
    [parameters, history] = trainMiniGPT(parameters, trStream, config, options, vaStream);

    generations = strings(numel(prompts), numel(temperatures));
    for promptIndex = 1:numel(prompts)
        for temperatureIndex = 1:numel(temperatures)
            rng(2026 + promptIndex * 10 + temperatureIndex, "twister");
            [generatedText, ~] = generateText(parameters, tokenizer, prompts(promptIndex), ...
                config, maximumNewTokens, temperatures(temperatureIndex), topK);
            generations(promptIndex, temperatureIndex) = generatedText;
        end
    end

    entry = struct;
    entry.parameters = parameters;
    entry.history = history;
    entry.generations = generations;
    entry.corpusName = corpusName;
    entry.corpusFile = corpusFile;
    entry.trainTokens = numel(trStream);
    entry.valTokens = numel(vaStream);
    entry.trainLines = nTrL;
    entry.valLines = nVaL;

    if modelIndex == 1
        results.modelA = entry;
    else
        results.modelB = entry;
    end

    % Exportar historiales CSV
    writetable(table(history.Iteration, history.Loss, history.GradientNorm, history.LearningRate, ...
        'VariableNames', {'Iteration','Loss','GradientNorm','LearningRate'}), ...
        fullfile(resultFolder, sprintf("model%s_history.csv", tag)));
    writetable(table(history.ValidationIteration, history.ValidationLoss, history.ValidationPerplexity, ...
        'VariableNames', {'ValidationIteration','ValidationLoss','ValidationPerplexity'}), ...
        fullfile(resultFolder, sprintf("model%s_val_history.csv", tag)));
end

results.config = config;
results.options = options;
results.tokenizer = tokenizer;
results.prompts = prompts;
results.temperatures = temperatures;
results.topK = topK;
results.maximumNewTokens = maximumNewTokens;
save(fullfile(resultFolder, "comparison_results.mat"), "results", "-v7.3");

% Exportar todas las generaciones en UTF-8 JSON y CSV
fid = fopen(fullfile(resultFolder, "generations.csv"), "w", "n", "UTF-8");
fprintf(fid, "Modelo,Prompt,Temperatura,Texto\n");
for modelIndex = 1:2
    if modelIndex == 1
        modelName = "A";
        generations = results.modelA.generations;
    else
        modelName = "B";
        generations = results.modelB.generations;
    end
    for promptIndex = 1:numel(prompts)
        for temperatureIndex = 1:numel(temperatures)
            text = char(generations(promptIndex, temperatureIndex));
            text = strrep(text, char(13), "");
            text = strrep(text, char(newline), " ");
            text = strrep(text, '"', '""');
            fprintf(fid, '%s,"%s",%.1f,"%s"\n', modelName, ...
                prompts(promptIndex), temperatures(temperatureIndex), text);
        end
    end
end
fclose(fid);

fprintf("\nResultados guardados en: %s\n", resultFolder);
end


function [trainText, valText, nTrain, nVal] = splitCorpusLines(corpusFile, trainRatio)
    raw = string(fileread(corpusFile));
    lines = splitlines(raw);
    lines = lines(strlength(strtrim(lines)) > 0);
    perm = randperm(numel(lines));
    nTrain = round(trainRatio * numel(lines));
    nVal = numel(lines) - nTrain;
    trainText = strjoin(lines(perm(1:nTrain)), newline) + newline;
    valText   = strjoin(lines(perm(nTrain+1:end)), newline) + newline;
end
