function tokenizer = trainByteBPE(corpusFile, numMerges, minFrequency)
%TRAINBYTEBPE Entrena un tokenizador BPE byte-level desde cero.
%
% tokenizer = trainByteBPE(corpusFile, numMerges, minFrequency)
%
% Entradas:
%   corpusFile   Ruta a un archivo de texto UTF-8.
%   numMerges    Numero maximo de fusiones BPE.
%   minFrequency Frecuencia minima exigida para realizar una fusion.
%
% Salida:
%   tokenizer    Estructura con las reglas BPE y el vocabulario.
%
% Los tokens 1...256 representan directamente los bytes 0...255.
% Cada fusion crea un token nuevo.

    arguments
        corpusFile (1,1) string
        numMerges (1,1) double {mustBeInteger,mustBeNonnegative}
        minFrequency (1,1) double {mustBeInteger,mustBePositive} = 2
    end

    if ~isfile(corpusFile)
        error("trainByteBPE:FileNotFound", ...
            "No se encuentra el corpus: %s", corpusFile);
    end

    text = readTextUTF8(corpusFile);
    bytes = unicode2native(char(text), "UTF-8");

    if isempty(bytes)
        error("trainByteBPE:EmptyCorpus", "El corpus esta vacio.");
    end

    % Byte 0 -> ID 1, ..., byte 255 -> ID 256.
    sequence = uint32(bytes(:).') + 1;

    mergeLeft  = zeros(1, numMerges, "uint32");
    mergeRight = zeros(1, numMerges, "uint32");

    idToBytes = cell(1, 256 + numMerges);
    for byteValue = 0:255
        idToBytes{byteValue + 1} = uint8(byteValue);
    end

    completedMerges = 0;

    fprintf("Bytes iniciales: %d\n", numel(sequence));
    fprintf("Entrenando hasta %d fusiones BPE...\n", numMerges);

    for mergeIndex = 1:numMerges
        if numel(sequence) < 2
            break;
        end

        adjacentPairs = [sequence(1:end-1).' sequence(2:end).'];
        [uniquePairs, ~, groupIndex] = unique(adjacentPairs, "rows");
        frequencies = accumarray(groupIndex, 1);

        [bestFrequency, bestPosition] = max(frequencies);

        if bestFrequency < minFrequency
            fprintf("Parada: frecuencia maxima %d < minFrequency %d.\n", ...
                bestFrequency, minFrequency);
            break;
        end

        bestPair = uniquePairs(bestPosition, :);
        newTokenID = uint32(256 + mergeIndex);

        mergeLeft(mergeIndex)  = bestPair(1);
        mergeRight(mergeIndex) = bestPair(2);

        idToBytes{double(newTokenID)} = [ ...
            idToBytes{double(bestPair(1))}, ...
            idToBytes{double(bestPair(2))}];

        sequence = replacePair(sequence, bestPair(1), bestPair(2), newTokenID);
        completedMerges = mergeIndex;

        if mergeIndex == 1 || mod(mergeIndex, 100) == 0
            fprintf("Fusion %d | frecuencia %d | longitud %d\n", ...
                mergeIndex, bestFrequency, numel(sequence));
        end
    end

    mergeLeft  = mergeLeft(1:completedMerges);
    mergeRight = mergeRight(1:completedMerges);
    idToBytes  = idToBytes(1:(256 + completedMerges));

    tokenizer = struct;
    tokenizer.type = "byte-level BPE";
    tokenizer.encoding = "UTF-8";
    tokenizer.numMerges = completedMerges;
    tokenizer.mergeLeft = mergeLeft;
    tokenizer.mergeRight = mergeRight;
    tokenizer.idToBytes = idToBytes;

    tokenizer.baseVocabSize = 256;
    tokenizer.bpeVocabSize = 256 + completedMerges;

    % Tokens especiales, fuera del vocabulario BPE.
    tokenizer.padID = uint32(tokenizer.bpeVocabSize + 1);
    tokenizer.bosID = uint32(tokenizer.bpeVocabSize + 2);
    tokenizer.eosID = uint32(tokenizer.bpeVocabSize + 3);
    tokenizer.vocabSize = tokenizer.bpeVocabSize + 3;

    tokenizer.trainingTokenIDs = sequence;

    fprintf("Entrenamiento terminado.\n");
    fprintf("Fusiones realizadas: %d\n", completedMerges);
    fprintf("Vocabulario total: %d tokens\n", tokenizer.vocabSize);
end


function output = replacePair(input, leftID, rightID, newID)
% Reemplaza apariciones no solapadas de [leftID rightID].

    n = numel(input);
    output = zeros(1, n, "uint32");

    readPosition = 1;
    writePosition = 1;

    while readPosition <= n
        if readPosition < n && ...
                input(readPosition) == leftID && ...
                input(readPosition + 1) == rightID

            output(writePosition) = newID;
            readPosition = readPosition + 2;
        else
            output(writePosition) = input(readPosition);
            readPosition = readPosition + 1;
        end

        writePosition = writePosition + 1;
    end

    output = output(1:(writePosition - 1));
end
