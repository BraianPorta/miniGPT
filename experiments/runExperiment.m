function outputFolder = runExperiment(mode, overrides)
%RUNEXPERIMENT Ejecuta la practica y deja sus evidencias en results/.
% runExperiment("gpt2",struct("executionEnvironment","gpu"))
    if nargin < 1, mode = "mini"; end
    if nargin < 2, overrides = struct; end
    mode = string(mode);
    if ~ismember(mode,["mini","gpt2"]), error("miniGPT:Mode","Modo mini o gpt2."); end
    projectRoot = setup_project();
    if ~license('test','Neural_Network_Toolbox')
        error("miniGPT:MissingToolbox","Se requiere Deep Learning Toolbox.");
    end
    resultsRoot = fullfile(projectRoot,"results");
    if ~isfolder(resultsRoot), mkdir(resultsRoot); end
    [~,suffix] = fileparts(tempname(resultsRoot));
    outputFolder = fullfile(resultsRoot,mode+"_"+string(datetime('now','Format','yyyyMMdd_HHmmss'))+"_"+string(suffix));
    mkdir(outputFolder);
    diary(fullfile(outputFolder,"execution.log"));
    cleanup = onCleanup(@() diary('off'));
    options = defaultTrainingOptions(mode,outputFolder);
    fields = fieldnames(overrides);
    for k = 1:numel(fields)
        name = fields{k};
        if ~isfield(options,name), error("miniGPT:UnknownOption","Opcion desconocida: %s",name); end
        options.(name) = overrides.(name);
    end
    if ~ismember(string(options.executionEnvironment),["cpu","gpu"])
        error("miniGPT:Device","executionEnvironment debe ser cpu o gpu.");
    end
    if mode == "gpt2"
        modelFolder = downloadGPT2(projectRoot);
        [parameters,config,tokenizer,provenance] = loadGPT2Pretrained(modelFolder);
        [dataset,tokenizer,manifest] = prepareDataset(fullfile(projectRoot,"data"),outputFolder,tokenizer);
    else
        [dataset,tokenizer,manifest] = prepareDataset(fullfile(projectRoot,"data"),outputFolder,[]);
        config.vocabSize = tokenizer.vocabSize; config.contextSize = 64;
        config.embeddingDim = 128; config.numHeads = 4;
        config.numLayers = 4; config.hiddenDim = 512;
        config.dropout = 0.1; config.attentionDropout = 0.1;
        % Independiente de cuanto RNG consuma entrenar o cargar BPE.
        rng(options.seed,'twister');
        parameters = initializeMiniGPT(config);
        provenance.Mode = mode;
        provenance.Initialization = "miniGPT desde pesos aleatorios; no es fine-tuning de GPT-2";
        provenance.ParameterCount = countParameters(parameters);
    end
    if options.sequenceLength > config.contextSize
        error("miniGPT:SequenceLength","sequenceLength supera el contexto del modelo.");
    end
    if options.executionEnvironment == "gpu"
        if ~canUseGPU, error("miniGPT:GPUUnavailable","GPU no disponible; utiliza cpu."); end
        parameters = mapParameterTree(parameters,@(x) dlarray(gpuArray(extractdata(x))));
        gpurng(options.seed);
    end
    baseline = parameters;
    save(fullfile(outputFolder,"tokenizer.mat"),"tokenizer","-v7.3");
    rng(options.seed,'twister');
    [parameters,history,trainingState] = trainMiniGPT(parameters,dataset.train,config,options,dataset.validation);
    % Test se consulta solo tras cerrar la seleccion; comparacion predeclarada.
    for split = ["train","validation","test"]
        metrics.before.(split) = evaluateMiniGPT(baseline,dataset.(split),config,options.sequenceLength);
        metrics.after.(split) = evaluateMiniGPT(parameters,dataset.(split),config,options.sequenceLength);
    end
    prompts = ["El riego por goteo ","Un invernadero necesita ", ...
        "La lectura de un libro ","Un viaje a la Luna "];
    comparisons = compareGenerations(baseline,parameters,tokenizer,config,prompts,[11 42 73]);
    % Guardar en CPU permite abrir el modelo en un equipo sin GPU.
    parameters = mapParameterTree(parameters,@(x) dlarray(gather(extractdata(x))));
    save(fullfile(outputFolder,"best_model.mat"),"parameters","config","tokenizer", ...
        "options","history","manifest","provenance","metrics","-v7.3");
    % No confundir momentos del ultimo paso con los del mejor modelo.
    trainingState.OptimizerState = mapParameterTree(trainingState.OptimizerState, ...
        @portableValue);
    save(fullfile(outputFolder,"training_state.mat"),"trainingState","-v7.3");
    exportExperiment(outputFolder,config,options,history,manifest,metrics,comparisons,provenance);
    fprintf("\nFinalizado. Mejor iteracion: %d. Resultados: %s\n",history.BestIteration,outputFolder);
end

function value = portableValue(value)
    if isa(value,'dlarray'), value = dlarray(gather(extractdata(value))); end
end
