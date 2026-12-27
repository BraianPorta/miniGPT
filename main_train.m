clear;
clc;

projectRoot = fileparts(mfilename("fullpath"));
addpath(fullfile(projectRoot, "tokenizer"));
addpath(fullfile(projectRoot, "model"));
addpath(fullfile(projectRoot, "training"));
addpath(fullfile(projectRoot, "generation"));

rng(42);

corpusFile = fullfile(projectRoot, "data", "corpus.txt");
tokenizerFile = fullfile(projectRoot, "tokenizer.mat");
checkpointFolder = fullfile(projectRoot, "checkpoints");

if ~isfolder(checkpointFolder)
    mkdir(checkpointFolder);
end

%% 1. Tokenizador
if isfile(tokenizerFile)
    loaded = load(tokenizerFile, "tokenizer");
    tokenizer = loaded.tokenizer;
else
    tokenizer = trainByteBPE(corpusFile, 500, 2);
    save(tokenizerFile, "tokenizer");
end

%% 2. Configuracion del mini-GPT
config.vocabSize = tokenizer.vocabSize;
config.contextSize = 64;
config.embeddingDim = 128;
config.numHeads = 4;
config.numLayers = 4;
config.hiddenDim = 4 * config.embeddingDim;
config.dropout = 0.10;
config.attentionDropout = 0.10;

%% 3. Opciones de entrenamiento
options.maxIterations = 2000;
options.miniBatchSize = 16;
options.learningRate = 3e-4;
options.minimumLearningRate = 3e-5;
options.warmupIterations = 100;
options.beta1 = 0.9;
options.beta2 = 0.95;
options.epsilon = 1e-8;
options.gradientClip = 1.0;
options.printEvery = 20;
options.checkpointEvery = 500;
options.checkpointFolder = checkpointFolder;

%% 4. Datos y parametros
tokenStream = createTokenStream(corpusFile, tokenizer);
fprintf("Tokens del corpus: %d\n", numel(tokenStream));

parameters = initializeMiniGPT(config);

%% 5. Entrenamiento
[parameters, history] = trainMiniGPT( ...
    parameters, tokenStream, config, options);

modelFile = fullfile(projectRoot, "miniGPT_trained.mat");
save(modelFile, ...
    "parameters", "tokenizer", "config", "options", "history", "-v7.3");

%% 6. Generacion de prueba
prompt = "La inteligencia artificial";
[text, ids] = generateText( ...
    parameters, tokenizer, prompt, config, 100, 0.8, 40);

fprintf("\n--- TEXTO GENERADO ---\n%s\n", text);

%% 7. Curva de perdida
figure;
plot(history.Iteration, history.Loss);
xlabel("Iteracion");
ylabel("Entropia cruzada");
title("Entrenamiento del mini-GPT");
grid on;
