function loss = causalCrossEntropy(logits, targets)
%CAUSALCROSSENTROPY NLL media sin reservar una matriz one-hot V x T x B.
    vocabularySize = size(logits, 1);
    scores = reshape(logits, vocabularySize, []);
    targets = double(targets(:));
    if size(scores, 2) ~= numel(targets) || any(targets < 1 | ...
            targets > vocabularySize | targets ~= fix(targets))
        error("miniGPT:InvalidTargets", "Dimensiones o IDs de objetivos invalidos.");
    end
    shifted = scores - max(scores, [], 1);
    indices = sub2ind([vocabularySize, numel(targets)], ...
        targets, (1:numel(targets)).');
    normalizer = log(sum(exp(shifted), 1));
    correctScores = reshape(shifted(indices), 1, []);
    loss = mean(normalizer - correctScores, "all");
end
