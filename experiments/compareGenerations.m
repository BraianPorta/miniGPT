function comparisons = compareGenerations(before, after, tokenizer, config, prompts, seeds)
%COMPAREGENERATIONS Misma semilla, prompt y muestreo en cada pareja.
    savedState = rng;
    cleanup = onCleanup(@() rng(savedState));
    temperature = 0.8; topK = 40; maxNew = 40;
    rows = cell(0,9);
    for prompt = prompts(:).'
        for seed = seeds(:).'
            for stage = ["before", "after"]
                if stage == "before", parameters = before; else, parameters = after; end
                rng(seed, "twister");
                prefix = encodeText(prompt, tokenizer, true, false);
                [text, ids] = generateText(parameters, tokenizer, prompt, config, maxNew, temperature, topK);
                continuation = decodeByteBPE(ids(numel(prefix)+1:end), tokenizer);
                rows(end+1,:) = {prompt, stage, seed, temperature, topK, maxNew, ...
                    continuation, text, string(jsonencode(double(ids(numel(prefix)+1:end))))};
            end
        end
    end
    comparisons = cell2table(rows, "VariableNames", ["Prompt", "Stage", "Seed", ...
        "Temperature", "TopK", "MaxNewTokens", "Continuation", "FullText", "NewTokenIDs"]);
    for name = ["Prompt","Stage","Continuation","FullText","NewTokenIDs"]
        comparisons.(name) = string(comparisons.(name));
    end
end
