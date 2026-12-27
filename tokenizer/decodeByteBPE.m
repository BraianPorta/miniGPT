function text = decodeByteBPE(tokenIDs, tokenizer)
%DECODEBYTEBPE Reconstruye texto a partir de identificadores BPE.
%
% Los tokens PAD, BOS y EOS se ignoran durante la decodificacion.

    arguments
        tokenIDs (1,:) {mustBeNumeric}
        tokenizer (1,1) struct
    end

    tokenIDs = uint32(tokenIDs);
    byteBuffer = uint8([]);

    for index = 1:numel(tokenIDs)
        tokenID = tokenIDs(index);

        if tokenID == tokenizer.padID || ...
           tokenID == tokenizer.bosID || ...
           tokenID == tokenizer.eosID
            continue;
        end

        if tokenID < 1 || tokenID > tokenizer.bpeVocabSize
            error("decodeByteBPE:InvalidToken", ...
                "El token %d no pertenece al vocabulario.", tokenID);
        end

        byteBuffer = [byteBuffer tokenizer.idToBytes{double(tokenID)}]; %#ok<AGROW>
    end

    text = string(native2unicode(byteBuffer, tokenizer.encoding));
end
