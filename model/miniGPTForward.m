function logits = miniGPTForward(parameters, tokenIDs, config, isTraining)
%MINIGPTFORWARD Propagacion de un Transformer decoder causal.
%
% tokenIDs: T x B, enteros entre 1 y vocabSize.
% logits:   V x T x B.
%
% Cada posicion solo puede atender a posiciones anteriores o a si misma.

    arguments
        parameters (1,1) struct
        tokenIDs {mustBeNumeric}
        config (1,1) struct
        isTraining (1,1) logical = false
    end

    tokenIDs = double(tokenIDs);
    [T, B] = size(tokenIDs);

    if T > config.contextSize
        error("miniGPTForward:ContextExceeded", ...
            "La secuencia tiene %d tokens y el contexto maximo es %d.", ...
            T, config.contextSize);
    end

    % Embedding de token: D x T x B.
    X = parameters.TokenEmbedding(:, tokenIDs(:));
    X = reshape(X, config.embeddingDim, T, B);

    % Embedding posicional compartido por el batch.
    P = parameters.PositionEmbedding(:, 1:T);
    P = reshape(P, config.embeddingDim, T, 1);
    X = X + P;

    X = dropoutForward(X, config.dropout, isTraining);

    for layerIndex = 1:config.numLayers
        block = parameters.(sprintf("Block%d", layerIndex));

        Y = layerNormForward(X, block.LN1Scale, block.LN1Bias);
        Y = causalSelfAttention(Y, block, config, isTraining);
        X = X + dropoutForward(Y, config.dropout, isTraining);

        Y = layerNormForward(X, block.LN2Scale, block.LN2Bias);
        Y = affine3D(block.W1, Y, block.B1);
        Y = geluForward(Y);
        Y = affine3D(block.W2, Y, block.B2);
        X = X + dropoutForward(Y, config.dropout, isTraining);
    end

    X = layerNormForward( ...
        X, parameters.FinalLNScale, parameters.FinalLNBias);

    % Weight tying: Wsalida = TokenEmbedding'.
    logits = pagemtimes(parameters.TokenEmbedding.', X);
    if isfield(parameters, "OutputBias")
        logits = logits + reshape(parameters.OutputBias, [], 1, 1);
    end
end


function Y = causalSelfAttention(X, block, config, isTraining)
    D = config.embeddingDim;
    H = config.numHeads;
    headDim = D / H;
    [~, T, B] = size(X);

    Q = affine3D(block.Wq, X, block.Bq);
    K = affine3D(block.Wk, X, block.Bk);
    V = affine3D(block.Wv, X, block.Bv);

    Q = reshape(Q, headDim, H, T, B);
    K = reshape(K, headDim, H, T, B);
    V = reshape(V, headDim, H, T, B);

    % Colocamos cada cabeza como una pagina independiente.
    Q = reshape(permute(Q, [1 3 2 4]), headDim, T, H*B);
    K = reshape(permute(K, [1 3 2 4]), headDim, T, H*B);
    V = reshape(permute(V, [1 3 2 4]), headDim, T, H*B);

    % scores(q,k,pagina) = Q(:,q)' * K(:,k)
    scores = pagemtimes(permute(Q, [2 1 3]), K);
    scores = scores / sqrt(single(headDim));

    % Triangulo superior: posiciones futuras. Se suma -1e9 antes de softmax.
    futureMask = triu(ones(T, T, "like", extractdata(Q)), 1);
    scores = scores - 1.0e9 * futureMask;

    weights = softmaxAlong(scores, 2);
    weights = dropoutForward(weights, config.attentionDropout, isTraining);

    % context(:,q) = sum_k V(:,k) * weights(q,k)
    context = pagemtimes(V, permute(weights, [2 1 3]));

    context = reshape(context, headDim, T, H, B);
    context = permute(context, [1 3 2 4]);
    context = reshape(context, D, T, B);

    Y = affine3D(block.Wo, context, block.Bo);
end


function Y = affine3D(W, X, bias)
% W: Dout x Din, X: Din x T x B, bias: Dout x 1
    Y = pagemtimes(W, X) + reshape(bias, [], 1, 1);
end


function Y = layerNormForward(X, scale, bias)
% Normaliza cada token sobre la dimension del embedding.
    epsilon = single(1e-5);
    mu = mean(X, 1);
    variance = mean((X - mu).^2, 1);
    Xhat = (X - mu) ./ sqrt(variance + epsilon);
    Y = Xhat .* reshape(scale, [], 1, 1) ...
        + reshape(bias, [], 1, 1);
end


function Y = geluForward(X)
% Aproximacion tanh usada habitualmente en Transformers.
    c = single(sqrt(2/pi));
    Y = single(0.5) .* X .* ...
        (single(1) + tanh(c .* (X + single(0.044715) .* X.^3)));
end


function Y = dropoutForward(X, probability, isTraining)
    if ~isTraining || probability <= 0
        Y = X;
        return;
    end

    keepProbability = single(1 - probability);
    mask = cast(rand(size(X), "like", extractdata(X)) < keepProbability, ...
        "like", extractdata(X));
    Y = X .* mask ./ keepProbability;
end


function Y = softmaxAlong(X, dimension)
% Softmax estable numericamente.
    maximum = max(X, [], dimension);
    exponentials = exp(X - maximum);
    Y = exponentials ./ sum(exponentials, dimension);
end
