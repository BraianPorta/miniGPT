function metrics = evaluateMiniGPT(parameters, documents, config, sequenceLength)
%EVALUATEMINIGPT Cada objetivo una vez, sin dropout ni gradientes.
% Se incluyen colas cortas. Nunca se cruza entre documentos o particiones.
    if ~iscell(documents), documents = {documents}; end
    totalNLL = 0;
    tokenCount = 0;
    for k = 1:numel(documents)
        ids = documents{k};
        for start = 1:sequenceLength:(numel(ids)-1)
            last = min(start + sequenceLength, numel(ids));
            inputs = reshape(ids(start:last-1), [], 1);
            targets = reshape(ids(start+1:last), [], 1);
            logits = miniGPTForward(parameters, inputs, config, false);
            loss = causalCrossEntropy(logits, targets);
            count = numel(targets);
            totalNLL = totalNLL + double(gather(extractdata(loss))) * count;
            tokenCount = tokenCount + count;
        end
    end
    if tokenCount == 0
        error("miniGPT:EmptyEvaluation", "La particion no tiene objetivos evaluables.");
    end
    metrics.Loss = totalNLL / tokenCount;
    metrics.Perplexity = exp(metrics.Loss);
    metrics.TokenCount = tokenCount;
    if ~isfinite(metrics.Loss)
        error("miniGPT:NonFiniteEvaluation", "La perdida de evaluacion no es finita.");
    end
end
