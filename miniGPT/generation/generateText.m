function [generatedText, generatedIDs] = generateText( ...
    parameters, tokenizer, prompt, config, ...
    maximumNewTokens, temperature, topK)
%GENERATETEXT Generacion autoregresiva token a token.

    arguments
        parameters (1,1) struct
        tokenizer (1,1) struct
        prompt {mustBeTextScalar}
        config (1,1) struct
        maximumNewTokens (1,1) double {mustBeInteger,mustBePositive} = 100
        temperature (1,1) double {mustBePositive} = 0.9
        topK (1,1) double {mustBeInteger,mustBePositive} = 40
    end

    % Alineado con createTokenStream.m (addBOS = false durante entrenamiento)
    generatedIDs = encodeByteBPE(prompt, tokenizer, false, false);

    for step = 1:maximumNewTokens
        context = generatedIDs(max(1, end-config.contextSize+1):end);
        inputIDs = reshape(context, [], 1);

        logits = miniGPTForward(parameters, inputIDs, config, false);
        lastLogits = logits(:, end, 1);
        lastLogits = double(gather(extractdata(lastLogits)));

        nextID = sampleFromLogits(lastLogits, temperature, topK);
        generatedIDs(end+1) = nextID; %#ok<AGROW>

        if nextID == tokenizer.eosID
            break;
        end
    end

    generatedText = decodeByteBPE(generatedIDs, tokenizer);
end
