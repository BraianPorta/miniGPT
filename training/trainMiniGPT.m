function [parameters, history] = trainMiniGPT( ...
    parameters, tokenStream, config, options)
%TRAINMINIGPT Entrenamiento completo mediante retropropagacion y Adam.

    arguments
        parameters (1,1) struct
        tokenStream (1,:) {mustBeNumeric}
        config (1,1) struct
        options (1,1) struct
    end

    state = initializeAdamState(parameters);

    history.Iteration = zeros(options.maxIterations, 1);
    history.Loss = zeros(options.maxIterations, 1);
    history.GradientNorm = zeros(options.maxIterations, 1);
    history.LearningRate = zeros(options.maxIterations, 1);

    averageLoss = NaN;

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

        if iteration == 1 || mod(iteration, options.printEvery) == 0
            perplexity = exp(min(averageLoss, 20));
            fprintf("Iter %6d | loss %.4f | media %.4f | ppl %.2f | grad %.3f | lr %.2e\n", ...
                iteration, lossValue, averageLoss, ...
                perplexity, normValue, learningRate);
        end

        if mod(iteration, options.checkpointEvery) == 0
            checkpointFile = fullfile(options.checkpointFolder, ...
                sprintf("checkpoint_%06d.mat", iteration));

            save(checkpointFile, ...
                "parameters", "config", "options", "history", "-v7.3");
        end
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
