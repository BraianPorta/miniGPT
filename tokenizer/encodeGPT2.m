function ids = encodeGPT2(text, tokenizer, addBOS, addEOS)
%ENCODEGPT2 Regex original, bytes reversibles y BPE por rango minimo.
    if nargin < 3, addBOS = false; end
    if nargin < 4, addEOS = false; end
    chunks = regexp(char(text),char(tokenizer.pattern),'match');
    ids = zeros(1,0,'uint32');
    for k = 1:numel(chunks)
        bytes = unicode2native(chunks{k},'UTF-8');
        symbols = tokenizer.byteEncoder(double(bytes)+1);
        pieces = arrayfun(@(x) {x},symbols);
        while numel(pieces) > 1
            bestRank = Inf; bestPair = {};
            for j = 1:numel(pieces)-1
                key = [pieces{j} char(0) pieces{j+1}];
                if isKey(tokenizer.mergeRanks,key) && tokenizer.mergeRanks(key)<bestRank
                    bestRank = tokenizer.mergeRanks(key);
                    bestPair = pieces(j:j+1);
                end
            end
            if isinf(bestRank), break; end
            merged = {}; j = 1;
            while j <= numel(pieces)
                if j<numel(pieces) && strcmp(pieces{j},bestPair{1}) && strcmp(pieces{j+1},bestPair{2})
                    merged{end+1} = [pieces{j} pieces{j+1}]; j = j+2;
                else
                    merged{end+1} = pieces{j}; j = j+1;
                end
            end
            pieces = merged;
        end
        for j = 1:numel(pieces), ids(end+1) = tokenizer.encoder(pieces{j}); end
    end
    if addBOS, ids = [tokenizer.bosID ids]; end
    if addEOS, ids = [ids tokenizer.eosID]; end
end
