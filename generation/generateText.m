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

    generatedIDs = encodeText(prompt, tokenizer, true, false);

    for step = 1:maximumNewTokens
        context = generatedIDs(max(1, end-config.contextSize+1):end);
        inputIDs = reshape(context, [], 1);

        logits = miniGPTForward(parameters, inputIDs, config, false);
        lastLogits = logits(:, end, 1);
        lastLogits = double(gather(extractdata(lastLogits)));
        % GPT-2 comparte BOS/EOS: su delimitador debe poder detener la salida.
        if tokenizer.padID ~= tokenizer.eosID, lastLogits(tokenizer.padID) = -Inf; end
        if tokenizer.bosID ~= tokenizer.eosID, lastLogits(tokenizer.bosID) = -Inf; end

        nextID = sampleFromLogits(lastLogits, temperature, topK);
        generatedIDs(end+1) = nextID; %#ok<AGROW>

        if nextID == tokenizer.eosID
            break;
        end
    end

    generatedText = decodeByteBPE(generatedIDs, tokenizer);
end
