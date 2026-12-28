function tokenStream = createTokenStream(corpusFile, tokenizer)
%CREATETOKENSTREAM Codifica el corpus completo y añade EOS.
%
% Para corpus grandes conviene posteriormente implementar lectura por bloques.

    arguments
        corpusFile (1,1) string
        tokenizer (1,1) struct
    end

    if ~isfile(corpusFile)
        error("No se encuentra el corpus: %s", corpusFile);
    end

    text = readTextUTF8(corpusFile);
    tokenStream = encodeText(text, tokenizer, true, true);

    if numel(tokenStream) < 2
        error("El corpus codificado debe contener al menos dos tokens.");
    end
end
