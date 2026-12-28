function outputFolder = main_train(overrides)
%MAIN_TRAIN Experimento educativo miniGPT desde cero con validacion.
    if nargin < 1, overrides = struct; end
    setup_project();
    outputFolder = runExperiment("mini",overrides);
end
