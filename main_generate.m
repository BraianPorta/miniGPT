function text = main_generate(modelFile, prompt)
%MAIN_GENERATE Usa el ultimo modelo nuevo o, si no hay, el modelo historico.
    root = setup_project();
    if nargin < 1 || strlength(string(modelFile)) == 0
        models = dir(fullfile(root,"results","*","best_model.mat"));
        if isempty(models)
            modelFile = fullfile(root,"miniGPT_trained.mat");
        else
            [~,index] = max([models.datenum]);
            modelFile = fullfile(models(index).folder,models(index).name);
        end
    end
    if nargin < 2, prompt = "El riego por goteo "; end
    loaded = load(modelFile,"parameters","tokenizer","config");
    fprintf("Modelo: %s\n",modelFile);
    text = generateText(loaded.parameters,loaded.tokenizer,prompt,loaded.config,80,0.8,40);
    fprintf("%s\n",text);
end
