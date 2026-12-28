function [parameters, config, tokenizer, provenance] = loadGPT2Pretrained(modelFolder)
%LOADGPT2PRETRAINED Importa GPT-2 Small sin reinicializar sus pesos.
% Conv1D HF almacena [entrada,salida]; nuestro forward usa [salida,entrada].
    rawConfig = jsondecode(char(readTextUTF8(fullfile(modelFolder,"config.json"))));
    if ~strcmp(rawConfig.model_type,'gpt2') || ~strcmp(rawConfig.activation_function,'gelu_new')
        error("miniGPT:UnsupportedModel","Se requiere GPT-2 con gelu_new.");
    end
    if rawConfig.n_embd ~= 768 || rawConfig.n_layer ~= 12 || rawConfig.n_head ~= 12 ...
            || rawConfig.vocab_size ~= 50257 || rawConfig.n_positions ~= 1024
        error("miniGPT:UnsupportedModel","Este importador esta destinado a GPT-2 Small 124M.");
    end
    if abs(rawConfig.layer_norm_epsilon-1e-5)>eps
        error("miniGPT:UnsupportedModel","Epsilon LayerNorm incompatible.");
    end
    config.vocabSize = rawConfig.vocab_size;
    config.contextSize = rawConfig.n_positions;
    config.embeddingDim = rawConfig.n_embd;
    config.numHeads = rawConfig.n_head;
    config.numLayers = rawConfig.n_layer;
    config.hiddenDim = 4*rawConfig.n_embd;
    config.dropout = rawConfig.resid_pdrop;
    config.attentionDropout = rawConfig.attn_pdrop;
    filename = fullfile(modelFolder,"model.safetensors");
    read = @(name) readSafeTensor(filename,name);
    D = config.embeddingDim;
    parameters.TokenEmbedding = dlarray(read("wte.weight").');
    parameters.PositionEmbedding = dlarray(read("wpe.weight").');
    assert(isequal(size(parameters.TokenEmbedding),[D,config.vocabSize]));
    assert(isequal(size(parameters.PositionEmbedding),[D,config.contextSize]));
    for layer = 1:config.numLayers
        prefix = "h."+string(layer-1)+".";
        qkv = read(prefix+"attn.c_attn.weight");
        bias = read(prefix+"attn.c_attn.bias");
        assert(isequal(size(qkv),[D,3*D]));
        block.Wq = dlarray(qkv(:,1:D).'); block.Bq = dlarray(bias(1:D));
        block.Wk = dlarray(qkv(:,D+1:2*D).'); block.Bk = dlarray(bias(D+1:2*D));
        block.Wv = dlarray(qkv(:,2*D+1:3*D).'); block.Bv = dlarray(bias(2*D+1:3*D));
        block.Wo = dlarray(read(prefix+"attn.c_proj.weight").');
        block.Bo = dlarray(read(prefix+"attn.c_proj.bias"));
        block.LN1Scale = dlarray(read(prefix+"ln_1.weight"));
        block.LN1Bias = dlarray(read(prefix+"ln_1.bias"));
        block.LN2Scale = dlarray(read(prefix+"ln_2.weight"));
        block.LN2Bias = dlarray(read(prefix+"ln_2.bias"));
        block.W1 = dlarray(read(prefix+"mlp.c_fc.weight").');
        block.B1 = dlarray(read(prefix+"mlp.c_fc.bias"));
        block.W2 = dlarray(read(prefix+"mlp.c_proj.weight").');
        block.B2 = dlarray(read(prefix+"mlp.c_proj.bias"));
        parameters.(sprintf("Block%d",layer)) = block;
    end
    parameters.FinalLNScale = dlarray(read("ln_f.weight"));
    parameters.FinalLNBias = dlarray(read("ln_f.bias"));
    % No OutputBias: GPT-2 utiliza solo la matriz de embedding compartida.
    tokenizer = loadGPT2Tokenizer(modelFolder);
    verifyGPT2Tokenizer(tokenizer);
    provenance.Mode = "gpt2";
    provenance.Initialization = "GPT-2 Small preentrenado, importado desde safetensors F32";
    provenance.Repository = "https://huggingface.co/openai-community/gpt2";
    provenance.Revision = "607a30d783dfa663caf39e06633721c8d4cfcd7e";
    provenance.ParameterCount = 124439808;
    assert(countParameters(parameters)==provenance.ParameterCount,"Recuento de parametros GPT-2 incorrecto.");
end
