function valLoss = evaluateValidationLoss(parameters, valTokenStream, config, maxWindows)
%EVALUATEVALIDATIONLOSS Calcula la entropia cruzada media en una muestra
%determinista y acotada de ventanas de validacion.
%
% Evalua hasta maxWindows ventanas equiespaciadas de longitud
% config.contextSize con isTraining = false (sin dropout ni gradientes).
% Si numel(valTokenStream) - config.contextSize > maxWindows, la metrica
% es una aproximacion determinista acotada y no la media sobre todas las
% ventanas posibles.

    arguments
        parameters (1,1) struct
        valTokenStream (1,:) {mustBeNumeric}
        config (1,1) struct
        maxWindows (1,1) double {mustBeInteger,mustBePositive} = 64
    end

    T = config.contextSize;
    maxStart = numel(valTokenStream) - T;
    if maxStart < 1
        error("evaluateValidationLoss:TooShort", ...
            "valTokenStream (%d tokens) debe superar contextSize (%d).", ...
            numel(valTokenStream), T);
    end

    if maxStart <= maxWindows
        starts = 1:maxStart;
    else
        starts = unique(round(linspace(1, maxStart, maxWindows)));
    end

    B = numel(starts);
    inputIDs = zeros(T, B, "uint32");
    targetIDs = zeros(T, B, "uint32");
    for idx = 1:B
        s = starts(idx);
        inputIDs(:, idx) = valTokenStream(s:s+T-1).';
        targetIDs(:, idx) = valTokenStream(s+1:s+T).';
    end

    % Evaluacion sin dropout y sin rastreo de gradientes
    logits = miniGPTForward(parameters, inputIDs, config, false);
    logitsData = double(gather(extractdata(logits)));

    % Log-softmax estable sobre la dimension del vocabulario
    maximum = max(logitsData, [], 1);
    shifted = logitsData - maximum;
    logProbabilities = shifted - log(sum(exp(shifted), 1));

    nll = 0;
    for b = 1:B
        for t = 1:T
            target = double(targetIDs(t, b));
            nll = nll - logProbabilities(target, t, b);
        end
    end

    valLoss = nll / (T * B);
end
