function [loss, gradients] = miniGPTLoss( ...
    parameters, inputIDs, targetIDs, config)
%MINIGPTLOSS Entropia cruzada causal y gradientes.

    logits = miniGPTForward(parameters, inputIDs, config, true);

    loss = causalCrossEntropy(logits, targetIDs);
    gradients = dlgradient(loss, parameters);
end
