function exportExperiment(folder, config, options, history, manifest, metrics, comparisons, provenance)
%EXPORTEXPERIMENT Resultados portables para la memoria, sin inventar mediciones.
    writetable(table(history.Iteration, history.Loss, history.GradientNorm, history.LearningRate, ...
        'VariableNames',{'Iteration','TrainingBatchLoss','GradientNorm','LearningRate'}), ...
        fullfile(folder,"training.csv"));
    writetable(table(history.ValidationIteration, history.ValidationLoss, ...
        'VariableNames',{'Iteration','ValidationLoss'}), fullfile(folder,"validation.csv"));
    writetable(comparisons, fullfile(folder,"generations.csv"), "Encoding", "UTF-8");
    report.Config = config; report.Options = options; report.Dataset = manifest;
    report.Metrics = metrics; report.BestIteration = history.BestIteration;
    report.BestValidationLoss = history.BestValidationLoss; report.StopReason = history.StopReason;
    report.ExecutedIterations = numel(history.Iteration); report.Provenance = provenance;
    report.MATLABVersion = version; report.Computer = computer;
    report.ExecutedAt = char(datetime('now','Format','yyyy-MM-dd HH:mm:ss'));
    writeTextUTF8(fullfile(folder,"summary.json"), jsonencode(report, "PrettyPrint", true));
    fig = figure("Visible","off");
    cleanup = onCleanup(@() close(fig));
    tiledlayout(2,1);
    nexttile; plot(history.Iteration,history.Loss,'Color',[0.65 0.72 0.8]); hold on;
    plot(history.ValidationIteration,history.ValidationLoss,'-o','LineWidth',1.5);
    xline(history.BestIteration,'--'); xlabel('Iteracion'); ylabel('NLL (nats/token)');
    legend('Train: lote con dropout','Validacion: fija, sin dropout','Mejor modelo'); grid on;
    nexttile; plot(history.Iteration,history.LearningRate); xlabel('Iteracion'); ylabel('Learning rate'); grid on;
    exportgraphics(fig, fullfile(folder,"learning_curves.png"), "Resolution", 180);
    lines = ["# Resultados de la ejecucion", "", ...
        "Modo: " + provenance.Mode, ...
        "Inicializacion: " + provenance.Initialization, ...
        "Mejor iteracion: " + string(history.BestIteration), ...
        "Motivo de parada: " + history.StopReason, "", ...
        "| Particion | NLL antes | NLL despues | PPL antes | PPL despues |", ...
        "|---|---:|---:|---:|---:|"];
    for name = ["train","validation","test"]
        a = metrics.before.(name); b = metrics.after.(name);
        lines(end+1) = sprintf('| %s | %.6f | %.6f | %.4f | %.4f |',name,a.Loss,b.Loss,a.Perplexity,b.Perplexity);
    end
    lines = [lines, "", "Las metricas antes/despues usan el mismo tokenizador y ventanas. " + ...
        "Test no interviene en la seleccion del modelo. El corpus incluido es sintetico y pequeno.", ...
        "", "![Curvas](learning_curves.png)", "", "## Generaciones comparables"];
    for k = 1:height(comparisons)
        lines = [lines, "", "### " + comparisons.Stage(k) + " — semilla " + string(comparisons.Seed(k)), ...
            "Prompt: " + comparisons.Prompt(k), "", comparisons.FullText(k)];
    end
    writeTextUTF8(fullfile(folder,"results.md"), join(lines,newline));
end
