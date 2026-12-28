function outputFolder = main_finetune_gpt2(overrides)
%MAIN_FINETUNE_GPT2 Ajuste de pesos preentrenados GPT-2 Small, no desde cero.
% Primera ejecucion: descarga unos 550 MB de pesos/tokenizador con revision fija.
    if nargin < 1, overrides = struct; end
    setup_project();
    outputFolder = runExperiment("gpt2",overrides);
end
