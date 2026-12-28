function modelFolder = downloadGPT2(projectRoot)
%DOWNLOADGPT2 Descarga explicita de GPT-2 Small, revision fijada, unos 550 MB.
% Se ejecuta al lanzar main_finetune_gpt2, no durante las pruebas rapidas.
    revision = "607a30d783dfa663caf39e06633721c8d4cfcd7e";
    modelFolder = fullfile(projectRoot,"pretrained","gpt2-124M");
    if ~isfolder(modelFolder), mkdir(modelFolder); end
    base = "https://huggingface.co/openai-community/gpt2/resolve/" + revision + "/";
    files = ["config.json", "vocab.json", "merges.txt", "model.safetensors"];
    for file = files
        target = fullfile(modelFolder,file);
        if ~isfile(target)
            fprintf("Descargando %s (GPT-2 preentrenado; requiere internet)...\n",file);
            temporary = target + ".part";
            websave(temporary, base+file, weboptions("Timeout",600));
            movefile(temporary,target);
        end
    end
    writeTextUTF8(fullfile(modelFolder,"revision.txt"),revision);
end
