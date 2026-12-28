function tokenID = sampleFromLogits(logits, temperature, topK)
%SAMPLEFROMLOGITS Muestreo con temperatura y top-k.

    arguments
        logits (:,1) double
        temperature (1,1) double {mustBePositive} = 1
        topK (1,1) double {mustBeInteger,mustBePositive} = 40
    end

    if any(isnan(logits)) || any(logits == Inf) || ~any(isfinite(logits))
        error("miniGPT:InvalidLogits", "Los logits no definen una distribucion valida.");
    end
    logits = logits / temperature;
    vocabularySize = numel(logits);
    topK = min(topK, vocabularySize);

    [topValues, topIndices] = maxk(logits, topK);
    topValues = topValues - max(topValues);
    probabilities = exp(topValues);
    probabilities = probabilities / sum(probabilities);

    randomValue = rand;
    cumulative = cumsum(probabilities);
    cumulative(end) = 1;
    selected = find(randomValue <= cumulative, 1, "first");

    tokenID = uint32(topIndices(selected));
end
