function pieces = tokenStrings(tokenIDs, tokenizer)
%TOKENSTRINGS Muestra el fragmento de texto asociado a cada token.
% Es una utilidad de diagnostico; algunos tokens byte-level aislados pueden
% no formar por si solos un caracter UTF-8 valido.

    arguments
        tokenIDs (1,:) {mustBeNumeric}
        tokenizer (1,1) struct
    end

    tokenIDs = uint32(tokenIDs);
    pieces = strings(size(tokenIDs));

    for index = 1:numel(tokenIDs)
        tokenID = tokenIDs(index);

        if tokenID == tokenizer.padID
            pieces(index) = "<PAD>";
        elseif tokenID == tokenizer.bosID
            pieces(index) = "<BOS>";
        elseif tokenID == tokenizer.eosID
            pieces(index) = "<EOS>";
        elseif tokenID >= 1 && tokenID <= tokenizer.bpeVocabSize
            bytes = tokenizer.idToBytes{double(tokenID)};
            try
                pieces(index) = string(native2unicode(bytes, tokenizer.encoding));
            catch
                pieces(index) = "<bytes:" + ...
                    strjoin(string(double(bytes)), ",") + ">";
            end
        else
            pieces(index) = "<INVALID>";
        end
    end
end
