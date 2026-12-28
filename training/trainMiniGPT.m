function [parameters, history, trainingState] = trainMiniGPT( ...
    parameters, trainDocuments, config, options, validationDocuments)
%TRAINMINIGPT Adam, validacion determinista, patience y mejor modelo.
    validateattributes(options.maxIterations, {'numeric'}, {'scalar','integer','positive'});
    validateattributes(options.validationFrequency, {'numeric'}, {'scalar','integer','positive'});
    validateattributes(options.validationPatience, {'numeric'}, {'scalar','integer','positive'});
    validateattributes(options.validationMinDelta, {'numeric'}, {'scalar','nonnegative','finite'});
    validateattributes(options.sequenceLength, {'numeric'}, {'scalar','integer','positive','<=',config.contextSize});
    if isempty(validationDocuments), error("miniGPT:MissingValidation", "Se requiere validacion separada."); end
    if ~isfolder(options.checkpointFolder), mkdir(options.checkpointFolder); end
    state = initializeAdamState(parameters);
    history.Iteration = zeros(options.maxIterations, 1);
    history.Loss = zeros(options.maxIterations, 1);
    history.GradientNorm = zeros(options.maxIterations, 1);
    history.LearningRate = zeros(options.maxIterations, 1);
    initial = evaluateMiniGPT(parameters, validationDocuments, config, options.sequenceLength);
    history.ValidationIteration = 0;
    history.ValidationLoss = initial.Loss;
    early.BestLoss = initial.Loss;
    early.BestIteration = 0;
    early.BadValidations = 0;
    bestParameters = parameters;
    averageLoss = NaN;
    reason = "maxIterations";

    for iteration = 1:options.maxIterations
        [inputs, targets] = getRandomMiniBatch(trainDocuments, ...
            options.sequenceLength, options.miniBatchSize);
        rate = cosineLearningRate(iteration, options);
        [loss, gradients] = dlfeval(@miniGPTLoss, parameters, inputs, targets, config);
        [gradients, norm] = clipGradients(gradients, options.gradientClip);
        lossValue = double(gather(extractdata(loss)));
        normValue = double(gather(extractdata(norm)));
        if ~isfinite(lossValue) || ~isfinite(normValue)
            error("miniGPT:NonFiniteTraining", "Perdida o gradiente no finito en iteracion %d.", iteration);
        end
        [parameters, state] = adamUpdateStruct(parameters, gradients, state, ...
            rate, options.beta1, options.beta2, options.epsilon);
        if isnan(averageLoss), averageLoss = lossValue;
        else, averageLoss = 0.95 * averageLoss + 0.05 * lossValue; end
        history.Iteration(iteration) = iteration;
        history.Loss(iteration) = lossValue;
        history.GradientNorm(iteration) = normValue;
        history.LearningRate(iteration) = rate;
        if iteration == 1 || mod(iteration, options.printEvery) == 0
            fprintf("Iter %d | train %.5f | EMA %.5f | grad %.3f | lr %.2e\n", ...
                iteration, lossValue, averageLoss, normValue, rate);
        end
        stop = false;
        if mod(iteration, options.validationFrequency) == 0 || iteration == options.maxIterations
            metrics = evaluateMiniGPT(parameters, validationDocuments, config, options.sequenceLength);
            history.ValidationIteration(end+1, 1) = iteration;
            history.ValidationLoss(end+1, 1) = metrics.Loss;
            [early, improved, stop] = updateEarlyStopping(early, metrics.Loss, ...
                iteration, options.validationPatience, options.validationMinDelta);
            if improved, bestParameters = parameters; end
            fprintf("  Validacion %.5f | mejor %.5f (iter %d) | paciencia %d/%d\n", ...
                metrics.Loss, early.BestLoss, early.BestIteration, ...
                early.BadValidations, options.validationPatience);
        end
        if options.checkpointEvery > 0 && mod(iteration, options.checkpointEvery) == 0
            optimizerState = state;
            randomState = rng;
            randomStateGPU = [];
            if isa(extractdata(parameters.TokenEmbedding),'gpuArray'), randomStateGPU = gpurng; end
            checkpointHistory = trimHistory(history, iteration);
            save(fullfile(options.checkpointFolder, sprintf("checkpoint_%06d.mat", iteration)), ...
                "parameters", "bestParameters", "optimizerState", "randomState", "randomStateGPU", ...
                "early", "config", "options", "checkpointHistory", "-v7.3");
        end
        if stop, reason = "validationPatience"; break; end
    end
    history = trimHistory(history, iteration);
    history.BestIteration = early.BestIteration;
    history.BestValidationLoss = early.BestLoss;
    history.StopReason = reason;
    trainingState.OptimizerState = state;
    trainingState.RandomState = rng;
    trainingState.RandomStateGPU = [];
    if isa(extractdata(parameters.TokenEmbedding),'gpuArray'), trainingState.RandomStateGPU = gpurng; end
    trainingState.LastIteration = iteration;
    trainingState.BestIteration = early.BestIteration;
    trainingState.Note = "El optimizador corresponde al ultimo paso; el modelo devuelto es el mejor por validacion.";
    parameters = bestParameters;
end

function output = trimHistory(input, n)
    output = input;
    for name = ["Iteration", "Loss", "GradientNorm", "LearningRate"]
        values = input.(name);
        output.(name) = values(1:n);
    end
end

function rate = cosineLearningRate(iteration, options)
    warmup = min(options.warmupIterations, options.maxIterations);
    if warmup > 0 && iteration <= warmup
        rate = options.learningRate * iteration / warmup;
    else
        p = min(1, max(0, (iteration-warmup) / max(1,options.maxIterations-warmup)));
        rate = options.minimumLearningRate + 0.5 * ...
            (options.learningRate-options.minimumLearningRate) * (1+cos(pi*p));
    end
end
