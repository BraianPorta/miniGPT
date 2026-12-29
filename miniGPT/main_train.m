clear;
clc;

projectRoot = fileparts(mfilename("fullpath"));
addpath(fullfile(projectRoot, "tokenizer"));
addpath(fullfile(projectRoot, "model"));
addpath(fullfile(projectRoot, "training"));
addpath(fullfile(projectRoot, "generation"));

rng(42, "twister");

corpusFile = fullfile(projectRoot, "data", "corpus_A_ia.txt");
tokenizerFile = fullfile(projectRoot, "tokenizer.mat");
checkpointFolder = fullfile(projectRoot, "checkpoints");

if ~isfolder(checkpointFolder)
    mkdir(checkpointFolder);
end

%% 1. Particion entrenamiento / validacion (80% / 20% por lineas)
lines = splitlines(string(fileread(corpusFile)));
lines = lines(strlength(strtrim(lines)) > 0);
perm = randperm(numel(lines));
numTrain = round(0.8 * numel(lines));
trainText = strjoin(lines(perm(1:numTrain)), newline) + newline;
valText   = strjoin(lines(perm(numTrain+1:end)), newline) + newline;

trainFile = fullfile(projectRoot, "data", "_tmp_train.txt");
fid = fopen(trainFile, "w", "n", "UTF-8");
fwrite(fid, char(trainText), "char");
fclose(fid);

%% 2. Tokenizador (entrenado solo con train para evitar fuga de datos)
tokenizer = trainByteBPE(trainFile, 250, 2);
save(tokenizerFile, "tokenizer");
delete(trainFile);

%% 3. Configuracion del mini-GPT
config.vocabSize = tokenizer.vocabSize;
config.contextSize = 64;
config.embeddingDim = 128;
config.numHeads = 4;
config.numLayers = 4;
config.hiddenDim = 4 * config.embeddingDim;
config.dropout = 0.10;
config.attentionDropout = 0.10;

%% 4. Opciones de entrenamiento (con validacion y patience)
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
options.checkpointFolder = checkpointFolder;
options.validationFrequency = 25;
options.validationPatience = 6;
options.validationMaxWindows = 64;

%% 5. Flujos de tokens y parametros
trainStream = encodeByteBPE(trainText, tokenizer, false, true);
valStream   = encodeByteBPE(valText, tokenizer, false, true);
fprintf("Tokens train: %d | Tokens validacion: %d\n", ...
    numel(trainStream), numel(valStream));

parameters = initializeMiniGPT(config);

%% 6. Entrenamiento con validacion periodica y early stopping
[parameters, history] = trainMiniGPT( ...
    parameters, trainStream, config, options, valStream);

modelFile = fullfile(projectRoot, "miniGPT_trained.mat");
save(modelFile, ...
    "parameters", "tokenizer", "config", "options", "history", "-v7.3");

%% 7. Generacion de prueba
prompt = "La inteligencia artificial ";
[text, ~] = generateText( ...
    parameters, tokenizer, prompt, config, 80, 0.8, 40);

fprintf("\n--- TEXTO GENERADO ---\n%s\n", text);

%% 8. Curva de perdida (train vs validacion)
figure;
plot(history.Iteration, history.Loss, "DisplayName", "Train loss"); hold on;
plot(history.ValidationIteration, history.ValidationLoss, "-o", ...
    "LineWidth", 1.5, "DisplayName", "Validation loss");
xline(history.BestIteration, "--", "DisplayName", "Mejor checkpoint");
xlabel("Iteracion");
ylabel("Entropia cruzada");
title("Entrenamiento mini-GPT con validacion y patience");
legend("Location", "northeast");
grid on;
