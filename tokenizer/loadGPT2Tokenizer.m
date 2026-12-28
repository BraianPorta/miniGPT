function tokenizer = loadGPT2Tokenizer(modelFolder)
%LOADGPT2TOKENIZER Conserva los 50257 IDs y el pretokenizador original.
% jsondecode de un objeto alteraria las claves que no son identificadores
% MATLAB. Se decodifica cada clave JSON por separado, sin renombrarla.
    vocabText = char(readTextUTF8(fullfile(modelFolder,"vocab.json")));
    entries = regexp(vocabText,'"((?:[^"\\]|\\.)*)"\s*:\s*(\d+)','tokens');
    encoder = containers.Map('KeyType','char','ValueType','uint32');
    vocabSize = numel(entries);
    if vocabSize ~= 50257, error("miniGPT:InvalidGPT2Vocabulary","Se esperan 50257 tokens."); end
    byteValues = [33:126 161:172 174:255];
    symbols = byteValues;
    extra = 0;
    for b = 0:255
        if ~ismember(b,byteValues)
            byteValues(end+1) = b;
            symbols(end+1) = 256+extra;
            extra = extra+1;
        end
    end
    byteEncoder = repmat(' ',1,256);
    reverse = -ones(1,max(symbols)+1);
    for k = 1:256
        byteEncoder(byteValues(k)+1) = char(symbols(k));
        reverse(symbols(k)+1) = byteValues(k);
    end
    idToBytes = cell(1,vocabSize);
    for k = 1:vocabSize
        piece = char(jsondecode(['"' entries{k}{1} '"']));
        id = uint32(str2double(entries{k}{2})+1);
        if id < 1 || id > vocabSize || ~isempty(idToBytes{double(id)})
            error("miniGPT:InvalidGPT2Vocabulary","IDs duplicados o fuera de rango.");
        end
        encoder(piece) = id;
        if strcmp(piece,'<|endoftext|>'), continue; end
        positions = double(piece)+1;
        if any(positions>numel(reverse)) || any(reverse(positions)<0)
            error("miniGPT:InvalidGPT2Vocabulary","Simbolo GPT-2 desconocido.");
        end
        idToBytes{double(id)} = uint8(reverse(positions));
    end
    eosID = encoder('<|endoftext|>');
    if eosID ~= 50257, error("miniGPT:InvalidGPT2Vocabulary","EOS incompatible."); end
    lines = splitlines(readTextUTF8(fullfile(modelFolder,"merges.txt")));
    ranks = containers.Map('KeyType','char','ValueType','double');
    rank = 0;
    for k = 1:numel(lines)
        line = char(lines(k));
        if isempty(line) || startsWith(line,'#'), continue; end
        pair = strsplit(line,' ');
        if numel(pair) ~= 2, error("miniGPT:InvalidGPT2Merges","Fusion invalida."); end
        rank = rank+1;
        ranks([pair{1} char(0) pair{2}]) = rank;
    end
    if rank ~= 50000, error("miniGPT:InvalidGPT2Merges","Se esperan 50000 fusiones."); end
    tokenizer.type = "gpt2"; tokenizer.encoding = "UTF-8";
    tokenizer.encoder = encoder; tokenizer.mergeRanks = ranks;
    tokenizer.byteEncoder = byteEncoder; tokenizer.idToBytes = idToBytes;
    tokenizer.vocabSize = vocabSize; tokenizer.bpeVocabSize = vocabSize-1;
    tokenizer.bosID = eosID; tokenizer.eosID = eosID; tokenizer.padID = eosID;
    tokenizer.pattern = "'s|'t|'re|'ve|'m|'ll|'d| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+";
end
