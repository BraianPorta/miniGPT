function [parameters, history] = trainMiniGPT( ...
    parameters, tokenStream, config, options, valTokenStream)
%TRAINMINIGPT Entrenamiento con validacion periodica, patience y Adam.
%
% Entradas:
%   parameters     Estructura de pesos dlarray.
%   tokenStream    Flujo de tokens de entrenamiento (1 x N).
%   config         Configuracion del modelo.
%   options        Hiperparametros de entrenamiento, incluyendo:
%                    - validationFrequency (defecto: 50)
%                    - validationPatience  (defecto: 5; 0 desactiva)
%                    - validationMaxWindows (defecto: 64)
%   valTokenStream Flujo de tokens de validacion (opcional).

    arguments
        parameters (1,1) struct
        tokenStream (1,:) {mustBeNumeric}
        config (1,1) struct
        options (1,1) struct
        valTokenStream (1,:) {mustBeNumeric} = []
    end

    useValidation = ~isempty(valTokenStream);
    if useValidation
        if isfield(options, "validationFrequency")
            valFreq = options.validationFrequency;
        else
            valFreq = 50;
        end
        if isfield(options, "validationPatience")
            patience = options.validationPatience;
        else
            patience = 5;
        end
        if isfield(options, "validationMaxWindows")
            maxValWindows = options.validationMaxWindows;
        else
            maxValWindows = 64;
        end
    else
        valFreq = inf;
        patience = 0;
        maxValWindows = 64;
    end

    state = initializeAdamState(parameters);

    history.Iteration = zeros(options.maxIterations, 1);
    history.Loss = zeros(options.maxIterations, 1);
    history.GradientNorm = zeros(options.maxIterations, 1);
    history.LearningRate = zeros(options.maxIterations, 1);

    history.ValidationIteration = [];
    history.ValidationLoss = [];
    history.ValidationPerplexity = [];
    history.BestValidationLoss = NaN;
    history.BestIteration = NaN;
    history.StoppedEarly = false;
    history.TotalIterations = options.maxIterations;
    history.ValidationFrequency = valFreq;
    history.ValidationPatience = patience;

    averageLoss = NaN;
    bestValLoss = inf;
    bestIteration = 0;
    bestParameters = [];
    patienceCounter = 0;

    for iteration = 1:options.maxIterations
        [inputIDs, targetIDs] = getRandomMiniBatch( ...
            tokenStream, config.contextSize, options.miniBatchSize);

        learningRate = cosineLearningRate( ...
            iteration, options.maxIterations, ...
            options.learningRate, options.minimumLearningRate, ...
            options.warmupIterations);

        [loss, gradients] = dlfeval( ...
            @miniGPTLoss, parameters, inputIDs, targetIDs, config);

        [gradients, gradientNorm] = clipGradients( ...
            gradients, options.gradientClip);

        [parameters, state] = adamUpdateStruct( ...
            parameters, gradients, state, learningRate, ...
            options.beta1, options.beta2, options.epsilon);

        lossValue = double(gather(extractdata(loss)));
        normValue = double(gather(extractdata(gradientNorm)));

        if isnan(averageLoss)
            averageLoss = lossValue;
        else
            averageLoss = 0.95 * averageLoss + 0.05 * lossValue;
        end

        history.Iteration(iteration) = iteration;
        history.Loss(iteration) = lossValue;
        history.GradientNorm(iteration) = normValue;
        history.LearningRate(iteration) = learningRate;

        % Evaluacion en validacion y control de early stopping (patience)
        valMessage = "";
        stopNow = false;
        if useValidation && (iteration == 1 || mod(iteration, valFreq) == 0 || iteration == options.maxIterations)
            valLoss = evaluateValidationLoss(parameters, valTokenStream, config, maxValWindows);
            valPPL = exp(min(valLoss, 20));

            history.ValidationIteration(end+1, 1) = iteration; %#ok<AGROW>
            history.ValidationLoss(end+1, 1) = valLoss; %#ok<AGROW>
            history.ValidationPerplexity(end+1, 1) = valPPL; %#ok<AGROW>

            if valLoss < bestValLoss
                bestValLoss = valLoss;
                bestIteration = iteration;
                bestParameters = parameters;
                patienceCounter = 0;
            else
                patienceCounter = patienceCounter + 1;
            end

            history.BestValidationLoss = bestValLoss;
            history.BestIteration = bestIteration;

            valMessage = sprintf(" | val %.4f | mejor %.4f (it %d) | pat %d/%d", ...
                valLoss, bestValLoss, bestIteration, patienceCounter, patience);

            if patience > 0 && patienceCounter >= patience
                stopNow = true;
            end
        end

        if iteration == 1 || mod(iteration, options.printEvery) == 0 || ~isempty(char(valMessage)) || stopNow
            perplexity = exp(min(averageLoss, 20));
            fprintf("Iter %6d | loss %.4f | media %.4f | ppl %.2f | grad %.3f | lr %.2e%s\n", ...
                iteration, lossValue, averageLoss, ...
                perplexity, normValue, learningRate, valMessage);
        end

        if mod(iteration, options.checkpointEvery) == 0
            checkpointFile = fullfile(options.checkpointFolder, ...
                sprintf("checkpoint_%06d.mat", iteration));

            save(checkpointFile, ...
                "parameters", "config", "options", "history", "-v7.3");
        end

        if stopNow
            fprintf("Early stopping activado en iteracion %d (patience = %d). Mejor val loss: %.4f en iteracion %d.\n", ...
                iteration, patience, bestValLoss, bestIteration);
            history.StoppedEarly = true;
            history.TotalIterations = iteration;
            history.Iteration = history.Iteration(1:iteration);
            history.Loss = history.Loss(1:iteration);
            history.GradientNorm = history.GradientNorm(1:iteration);
            history.LearningRate = history.LearningRate(1:iteration);
            break;
        end
    end

    if useValidation && ~isempty(bestParameters)
        parameters = bestParameters;
        fprintf("Modelo restaurado al mejor punto de validacion (iter %d, val loss %.4f).\n", ...
            bestIteration, bestValLoss);
    end
end


function learningRate = cosineLearningRate( ...
    iteration, maxIterations, peakRate, minimumRate, warmupIterations)

    if warmupIterations > 0 && iteration <= warmupIterations
        learningRate = peakRate * iteration / warmupIterations;
        return;
    end

    progress = (iteration - warmupIterations) / ...
        max(1, maxIterations - warmupIterations);
    progress = min(max(progress, 0), 1);

    learningRate = minimumRate + ...
        0.5 * (peakRate - minimumRate) * (1 + cos(pi * progress));
end
