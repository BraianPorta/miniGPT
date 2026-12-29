clear;
clc;

projectRoot = fileparts(mfilename("fullpath"));
addpath(fullfile(projectRoot, "tokenizer"));
addpath(fullfile(projectRoot, "model"));
addpath(fullfile(projectRoot, "generation"));

modelFile = fullfile(projectRoot, "miniGPT_trained.mat");

if ~isfile(modelFile)
    error("Primero ejecuta main_train.m.");
end

loaded = load(modelFile, ...
    "parameters", "tokenizer", "config");

prompt = "Un modelo de lenguaje";
maximumNewTokens = 150;
temperature = 0.8;
topK = 40;

[text, tokenIDs] = generateText( ...
    loaded.parameters, loaded.tokenizer, prompt, loaded.config, ...
    maximumNewTokens, temperature, topK);

fprintf("%s\n", text);
