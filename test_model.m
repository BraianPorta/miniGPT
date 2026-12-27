clear;
clc;

projectRoot = fileparts(mfilename("fullpath"));
addpath(fullfile(projectRoot, "tokenizer"));
addpath(fullfile(projectRoot, "model"));
addpath(fullfile(projectRoot, "training"));

rng(1);

corpusFile = fullfile(projectRoot, "data", "corpus.txt");
tokenizer = trainByteBPE(corpusFile, 50, 2);

config.vocabSize = tokenizer.vocabSize;
config.contextSize = 8;
config.embeddingDim = 32;
config.numHeads = 4;
config.numLayers = 2;
config.hiddenDim = 128;
config.dropout = 0;
config.attentionDropout = 0;

parameters = initializeMiniGPT(config);
tokenStream = createTokenStream(corpusFile, tokenizer);
[X, T] = getRandomMiniBatch(tokenStream, config.contextSize, 2);

logits = miniGPTForward(parameters, X, config, false);
assert(isequal(size(logits), ...
    [config.vocabSize, config.contextSize, 2]));

[loss, gradients] = dlfeval( ...
    @miniGPTLoss, parameters, X, T, config);

lossValue = double(extractdata(loss));
assert(isfinite(lossValue));
assert(lossValue > 0);

fprintf("Dimensiones de logits correctas.\n");
fprintf("Loss inicial: %.4f\n", lossValue);
fprintf("Prueba estructural superada.\n");
