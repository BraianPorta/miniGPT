function [inputIDs, targetIDs] = getRandomMiniBatch( ...
    tokenStream, contextSize, miniBatchSize)
%GETRANDOMMINIBATCH Extrae ventanas aleatorias entrada/objetivo.
%
% inputIDs y targetIDs tienen dimensiones T x B.
% targetIDs es inputIDs desplazado una posicion.

    arguments
        tokenStream (1,:) {mustBeNumeric}
        contextSize (1,1) double {mustBeInteger,mustBePositive}
        miniBatchSize (1,1) double {mustBeInteger,mustBePositive}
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
