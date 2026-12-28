function [inputIDs, targetIDs] = getRandomMiniBatch( ...
    tokenStream, contextSize, miniBatchSize)
%GETRANDOMMINIBATCH Extrae ventanas aleatorias entrada/objetivo.
%
% inputIDs y targetIDs tienen dimensiones T x B.
% targetIDs es inputIDs desplazado una posicion.

    arguments
        tokenStream
        contextSize (1,1) double {mustBeInteger,mustBePositive}
        miniBatchSize (1,1) double {mustBeInteger,mustBePositive}
    end

    if iscell(tokenStream)
        counts = max(cellfun(@numel, tokenStream) - contextSize, 0);
        cumulative = cumsum(counts);
        if isempty(cumulative) || cumulative(end) == 0
            error("miniGPT:ShortTrainingData", ...
                "Ningun documento tiene mas de %d tokens. Reduce sequenceLength.", contextSize);
        end
        inputIDs = zeros(contextSize, miniBatchSize, "uint32");
        targetIDs = zeros(contextSize, miniBatchSize, "uint32");
        draws = randi(cumulative(end), 1, miniBatchSize);
        for b = 1:miniBatchSize
            doc = find(draws(b) <= cumulative, 1);
            previous = 0;
            if doc > 1, previous = cumulative(doc-1); end
            s = draws(b) - previous;
            ids = tokenStream{doc};
            inputIDs(:, b) = ids(s:s+contextSize-1).';
            targetIDs(:, b) = ids(s+1:s+contextSize).';
        end
        return;
    end
    maximumStart = numel(tokenStream) - contextSize;

    if maximumStart < 1
        error("El corpus debe contener mas de contextSize tokens.");
    end

    starts = randi(maximumStart, 1, miniBatchSize);
    inputIDs = zeros(contextSize, miniBatchSize, "uint32");
    targetIDs = zeros(contextSize, miniBatchSize, "uint32");

    for batchIndex = 1:miniBatchSize
        s = starts(batchIndex);
        inputIDs(:, batchIndex) = tokenStream(s:s+contextSize-1).';
        targetIDs(:, batchIndex) = tokenStream(s+1:s+contextSize).';
    end
end
