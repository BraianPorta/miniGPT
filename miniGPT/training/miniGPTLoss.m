function [loss, gradients] = miniGPTLoss( ...
    parameters, inputIDs, targetIDs, config)
%MINIGPTLOSS Entropia cruzada causal y gradientes.

    logits = miniGPTForward(parameters, inputIDs, config, true);

    V = config.vocabSize;
    [T, B] = size(targetIDs);

    % Log-softmax estable sobre el vocabulario.
    maximum = max(logits, [], 1);
    shifted = logits - maximum;
    logProbabilities = shifted - log(sum(exp(shifted), 1));

    % One-hot V x T x B. Adecuado para el mini-modelo educativo.
    targets = double(targetIDs(:));
    linear = sub2ind([V, T*B], targets, (1:T*B).');
    oneHot = zeros(V, T*B, "single");
    oneHot(linear) = 1;
    oneHot = reshape(oneHot, V, T, B);

    loss = -sum(oneHot .* logProbabilities, "all") / single(T*B);
    gradients = dlgradient(loss, parameters);
end
