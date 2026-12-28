function options = defaultTrainingOptions(mode, outputFolder)
    options.maxIterations = 1000;
    options.miniBatchSize = 8;
    options.sequenceLength = 64;
    options.learningRate = 3e-4;
    options.minimumLearningRate = 3e-5;
    options.warmupIterations = 50;
    options.beta1 = 0.9;
    options.beta2 = 0.95;
    options.epsilon = 1e-8;
    options.gradientClip = 1;
    options.printEvery = 20;
    options.validationFrequency = 25;
    options.validationPatience = 5;
    options.validationMinDelta = 1e-4;
    options.checkpointEvery = 250;
    options.checkpointFolder = fullfile(outputFolder, "checkpoints");
    options.executionEnvironment = "cpu";
    options.seed = 42;
    if mode == "gpt2"
        options.maxIterations = 300;
        options.miniBatchSize = 1;
        options.sequenceLength = 32;
        options.learningRate = 2e-5;
        options.minimumLearningRate = 2e-6;
        options.warmupIterations = 20;
        % Evitar varios GB de checkpoints periodicos por defecto.
        options.checkpointEvery = 0;
    end
end
