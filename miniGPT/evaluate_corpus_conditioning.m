function metrics = evaluate_corpus_conditioning()
%EVALUATE_CORPUS_CONDITIONING Reproduce de forma exacta la evaluacion cruzada
%de dominio (muestra fija de 64 ventanas vs. todas las ventanas posibles) y
%los recuentos lexicos sobre las 12 continuaciones generadas por
%run_corpus_comparison.m.
%
% Salida:
%   metrics  Estructura con perdidas, perplejidades y recuentos lexicos.
%   Guarda tambien experiments/corpus_comparison/conditioning_metrics.csv.

    projectRoot = fileparts(mfilename("fullpath"));
    addpath(fullfile(projectRoot, "tokenizer"));
    addpath(fullfile(projectRoot, "model"));
    addpath(fullfile(projectRoot, "training"));
    addpath(fullfile(projectRoot, "generation"));

    resultFolder = fullfile(projectRoot, "experiments", "corpus_comparison");
    resultsFile = fullfile(resultFolder, "comparison_results.mat");
    if ~isfile(resultsFile)
        error("evaluate_corpus_conditioning:MissingResults", ...
            "Ejecuta primero run_corpus_comparison.m para generar %s.", resultsFile);
    end

    loaded = load(resultsFile, "results");
    R = loaded.results;
    tk = R.tokenizer;
    cfg = R.config;

    % Reconstruir la misma particion 80/20 de validacion usada al entrenar
    corpusAFile = fullfile(projectRoot, "data", "corpus_A_ia.txt");
    corpusBFile = fullfile(projectRoot, "data", "corpus_B_naturaleza.txt");

    rng(42, "twister");
    [~, valTextA] = splitCorpusLines(corpusAFile, 0.80);
    rng(42, "twister");
    [~, valTextB] = splitCorpusLines(corpusBFile, 0.80);

    valA = encodeByteBPE(valTextA, tk, false, true);
    valB = encodeByteBPE(valTextB, tk, false, true);

    nWinA = numel(valA) - cfg.contextSize;
    nWinB = numel(valB) - cfg.contextSize;

    %% 1. Evaluacion cruzada de dominio (64 ventanas fijas vs. todas)
    A_valA_64  = evaluateValidationLoss(R.modelA.parameters, valA, cfg, 64);
    A_valA_all = evaluateValidationLoss(R.modelA.parameters, valA, cfg, nWinA);
    A_valB_64  = evaluateValidationLoss(R.modelA.parameters, valB, cfg, 64);
    A_valB_all = evaluateValidationLoss(R.modelA.parameters, valB, cfg, nWinB);

    B_valB_64  = evaluateValidationLoss(R.modelB.parameters, valB, cfg, 64);
    B_valB_all = evaluateValidationLoss(R.modelB.parameters, valB, cfg, nWinB);
    B_valA_64  = evaluateValidationLoss(R.modelB.parameters, valA, cfg, 64);
    B_valA_all = evaluateValidationLoss(R.modelB.parameters, valA, cfg, nWinA);

    %% 2. Recuentos lexicos automaticos (excluyendo el prompt)
    iaRoots = ["aten", "entr", "pérd", "perd", "mode", "probib", "probab", ...
        "caus", "toke", "grad", "optim", "clave", "embed", "valid", "dida", ...
        "gener", "lineal", "red ", "capa", "pesos", "logit", "soft", "temp", ...
        "aprend", "iterac", "batch", "drop", "norm"];
    natRoots = ["agua", "río", "rio", "plan", "aire", "humed", "fauna", "mar", ...
        "acui", "acuí", "estac", "observ", "anim", "clim", "bosq", "lluv", ...
        "suel", "sol", "vient", "veget", "monta", "espec", "ecos", "háb", ...
        "primav", "otoñ", "flores", "aves", "nieve", "niebl", "duna"];

    wordsA = unique(extractWords(fileread(corpusAFile)));
    wordsB = unique(extractWords(fileread(corpusBFile)));
    sharedWords = intersect(wordsA, wordsB);
    uniqA = setdiff(wordsA, sharedWords);
    uniqB = setdiff(wordsB, sharedWords);

    lexA = countDomainHits(R.modelA.generations, R.prompts, R.temperatures, iaRoots, natRoots, uniqA, uniqB);
    lexB = countDomainHits(R.modelB.generations, R.prompts, R.temperatures, iaRoots, natRoots, uniqA, uniqB);

    %% 3. Mostrar resumen por consola
    fprintf("=== EVALUACION CRUZADA DE DOMINIO ===\n");
    fprintf("Modelo A -> valA (IA):         64w=%.4f (PPL %.2f) | %dw=%.4f (PPL %.2f)\n", ...
        A_valA_64, exp(A_valA_64), nWinA, A_valA_all, exp(A_valA_all));
    fprintf("Modelo A -> valB (Naturaleza): 64w=%.4f (PPL %.2f) | %dw=%.4f (PPL %.2f)\n", ...
        A_valB_64, exp(A_valB_64), nWinB, A_valB_all, exp(A_valB_all));
    fprintf("Modelo B -> valB (Naturaleza): 64w=%.4f (PPL %.2f) | %dw=%.4f (PPL %.2f)\n", ...
        B_valB_64, exp(B_valB_64), nWinB, B_valB_all, exp(B_valB_all));
    fprintf("Modelo B -> valA (IA):         64w=%.4f (PPL %.2f) | %dw=%.4f (PPL %.2f)\n", ...
        B_valA_64, exp(B_valA_64), nWinA, B_valA_all, exp(B_valA_all));

    fprintf("\n=== RECUENTOS LEXICOS (6 continuaciones/modelo, prompt excluido) ===\n");
    fprintf("Modelo A: raices IA=%d vs Nat=%d | palabras excl. IA=%d/%d (%.1f%%), Nat=%d/%d (%.1f%%)\n", ...
        lexA.iaRoots, lexA.natRoots, lexA.uniqA, lexA.totalWords, 100*lexA.uniqA/max(1,lexA.totalWords), ...
        lexA.uniqB, lexA.totalWords, 100*lexA.uniqB/max(1,lexA.totalWords));
    fprintf("Modelo B: raices IA=%d vs Nat=%d | palabras excl. IA=%d/%d (%.1f%%), Nat=%d/%d (%.1f%%)\n", ...
        lexB.iaRoots, lexB.natRoots, lexB.uniqA, lexB.totalWords, 100*lexB.uniqA/max(1,lexB.totalWords), ...
        lexB.uniqB, lexB.totalWords, 100*lexB.uniqB/max(1,lexB.totalWords));

    %% 4. Exportar CSV reproducible
    outCsv = fullfile(resultFolder, "conditioning_metrics.csv");
    tbl = table( ...
        ["A";"A";"B";"B"], ...
        ["valA (IA)";"valB (Naturaleza)";"valB (Naturaleza)";"valA (IA)"], ...
        [A_valA_64; A_valB_64; B_valB_64; B_valA_64], ...
        [A_valA_all; A_valB_all; B_valB_all; B_valA_all], ...
        [exp(A_valA_all); exp(A_valB_all); exp(B_valB_all); exp(B_valA_all)], ...
        [nWinA; nWinB; nWinB; nWinA], ...
        [lexA.iaRoots; lexA.natRoots; lexB.natRoots; lexB.iaRoots], ...
        'VariableNames', {'Modelo','ConjuntoVal','Loss_64Ventanas','Loss_TodasVentanas','PPL_TodasVentanas','NumVentanas','RaicesDominio_Generadas'});
    writetable(tbl, outCsv);
    fprintf("\nCSV guardado en: %s\n", outCsv);

    metrics = struct();
    metrics.crossDomain = tbl;
    metrics.lexicalModelA = lexA;
    metrics.lexicalModelB = lexB;
    metrics.nWinA = nWinA;
    metrics.nWinB = nWinB;
end


function [trainText, valText] = splitCorpusLines(corpusFile, trainRatio)
    raw = string(fileread(corpusFile));
    lines = splitlines(raw);
    lines = lines(strlength(strtrim(lines)) > 0);
    perm = randperm(numel(lines));
    nTrain = round(trainRatio * numel(lines));
    trainText = strjoin(lines(perm(1:nTrain)), newline) + newline;
    valText   = strjoin(lines(perm(nTrain+1:end)), newline) + newline;
end


function stats = countDomainHits(generations, prompts, temperatures, iaRoots, natRoots, uniqA, uniqB)
    stats = struct('iaRoots', 0, 'natRoots', 0, 'uniqA', 0, 'uniqB', 0, 'totalWords', 0);
    for pIdx = 1:numel(prompts)
        pr = char(prompts(pIdx));
        for tIdx = 1:numel(temperatures)
            fullTxt = char(generations(pIdx, tIdx));
            if startsWith(fullTxt, pr)
                cont = lower(fullTxt(numel(pr)+1:end));
            else
                cont = lower(fullTxt);
            end
            for k = 1:numel(iaRoots)
                if contains(cont, char(iaRoots(k))), stats.iaRoots = stats.iaRoots + 1; end
            end
            for k = 1:numel(natRoots)
                if contains(cont, char(natRoots(k))), stats.natRoots = stats.natRoots + 1; end
            end
            ws = extractWords(cont);
            stats.totalWords = stats.totalWords + numel(ws);
            stats.uniqA = stats.uniqA + sum(ismember(ws, uniqA));
            stats.uniqB = stats.uniqB + sum(ismember(ws, uniqB));
        end
    end
end


function ws = extractWords(txt)
    parts = regexp(lower(string(txt)), '[a-záéíóúüñ]+', 'match');
    if isempty(parts)
        ws = strings(0, 1);
    else
        ws = string(parts(:));
    end
end
