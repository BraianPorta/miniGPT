function [dataset, tokenizer, manifest] = prepareDataset(dataFolder, outputFolder, tokenizer)
%PREPAREDATASET Particiones por documento, sin ajustar BPE con validacion/test.
    names = ["train", "validation", "test"];
    allDocuments = strings(0,1);
    manifest = struct;
    for name = names
        filename = fullfile(dataFolder, name + ".txt");
        text = readTextUTF8(filename);
        pieces = strip(string(regexp(char(text), '\n[ \t]*\n', 'split')));
        pieces = pieces(strlength(pieces) > 0);
        if isempty(pieces), error("miniGPT:EmptyPartition", "Particion vacia: %s", name); end
        for doc = pieces(:).'
            if any(allDocuments == doc)
                error("miniGPT:DuplicateDocument", "Documento repetido en %s; elimina la fuga o duplicado.", name);
            end
            allDocuments(end+1,1) = doc;
        end
        texts.(name) = pieces;
        manifest.(name).Documents = numel(pieces);
        manifest.(name).BytesUTF8 = numel(unicode2native(char(text), "UTF-8"));
        % Guardar la copia normalizada exacta que permite repetir esta ejecucion.
        writeTextUTF8(fullfile(outputFolder, name + ".txt"), text);
    end
    if nargin < 3 || isempty(tokenizer)
        tokenizer = trainByteBPE(fullfile(outputFolder,"train.txt"), 250, 2);
    end
    for name = names
        documents = cell(1, numel(texts.(name)));
        partitionTexts = texts.(name);
        for k = 1:numel(documents)
            documents{k} = encodeText(partitionTexts(k), tokenizer, true, true);
        end
        dataset.(name) = documents;
        manifest.(name).TokensWithDelimiters = sum(cellfun(@numel, documents));
    end
    manifest.Note = "Documentos separados por lineas vacias; BOS/EOS por documento; texto UTF-8 normalizado a LF.";
end
