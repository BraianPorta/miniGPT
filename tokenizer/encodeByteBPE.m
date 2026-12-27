function tokenIDs = encodeByteBPE(text, tokenizer, addBOS, addEOS)
%ENCODEBYTEBPE Convierte texto UTF-8 en identificadores BPE.
%
% tokenIDs = encodeByteBPE(text, tokenizer)
% tokenIDs = encodeByteBPE(text, tokenizer, addBOS, addEOS)

    arguments
        text {mustBeTextScalar}
        tokenizer (1,1) struct
        addBOS (1,1) logical = false
        addEOS (1,1) logical = false
    end

    bytes = unicode2native(char(text), tokenizer.encoding);
    tokenIDs = uint32(bytes(:).') + 1;

    for mergeIndex = 1:tokenizer.numMerges
        tokenIDs = replacePair( ...
            tokenIDs, ...
            tokenizer.mergeLeft(mergeIndex), ...
            tokenizer.mergeRight(mergeIndex), ...
            uint32(256 + mergeIndex));
    end

    if addBOS
        tokenIDs = [tokenizer.bosID tokenIDs];
    end

    if addEOS
        tokenIDs = [tokenIDs tokenizer.eosID];
    end
end


function output = replacePair(input, leftID, rightID, newID)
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
