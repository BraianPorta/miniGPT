function parameters = initializeMiniGPT(config)
%INITIALIZEMINIGPT Inicializa todos los parametros entrenables.
%
% Los tensores usan:
%   D = dimension del embedding
%   F = dimension interna feed-forward
%   V = vocabulario
%   T = longitud maxima de contexto
%
% La matriz TokenEmbedding tiene tamaño D x V.
% La salida reutiliza su traspuesta (weight tying), como GPT-2.

    arguments
        config (1,1) struct
    end

    required = ["vocabSize","contextSize","embeddingDim", ...
        "numHeads","numLayers","hiddenDim"];

    for name = required
        if ~isfield(config, name)
            error("initializeMiniGPT:MissingConfig", ...
                "Falta config.%s", name);
        end
    end

    D = config.embeddingDim;
    F = config.hiddenDim;
    V = config.vocabSize;
    T = config.contextSize;

    if mod(D, config.numHeads) ~= 0
        error("embeddingDim debe ser divisible por numHeads.");
    end

    sigma = 0.02;

    parameters = struct;
    parameters.TokenEmbedding = dlarray( ...
        sigma * randn(D, V, "single"));
    parameters.PositionEmbedding = dlarray( ...
        sigma * randn(D, T, "single"));

    for layerIndex = 1:config.numLayers
        name = sprintf("Block%d", layerIndex);

        block = struct;

        block.LN1Scale = dlarray(ones(D, 1, "single"));
        block.LN1Bias  = dlarray(zeros(D, 1, "single"));

        block.Wq = dlarray(sigma * randn(D, D, "single"));
        block.Wk = dlarray(sigma * randn(D, D, "single"));
        block.Wv = dlarray(sigma * randn(D, D, "single"));
        block.Wo = dlarray(sigma * randn(D, D, "single"));

        block.Bq = dlarray(zeros(D, 1, "single"));
        block.Bk = dlarray(zeros(D, 1, "single"));
        block.Bv = dlarray(zeros(D, 1, "single"));
        block.Bo = dlarray(zeros(D, 1, "single"));

        block.LN2Scale = dlarray(ones(D, 1, "single"));
        block.LN2Bias  = dlarray(zeros(D, 1, "single"));

        block.W1 = dlarray(sigma * randn(F, D, "single"));
        block.B1 = dlarray(zeros(F, 1, "single"));
        block.W2 = dlarray(sigma * randn(D, F, "single"));
        block.B2 = dlarray(zeros(D, 1, "single"));

        parameters.(name) = block;
    end

    parameters.FinalLNScale = dlarray(ones(D, 1, "single"));
    parameters.FinalLNBias  = dlarray(zeros(D, 1, "single"));
    parameters.OutputBias   = dlarray(zeros(V, 1, "single"));
end
