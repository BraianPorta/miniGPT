function [state, improved, stop] = updateEarlyStopping(state, loss, iteration, patience, minDelta)
%UPDATEEARLYSTOPPING Patience cuenta validaciones consecutivas, no iteraciones.
    if ~isfinite(loss)
        error("miniGPT:NonFiniteValidation", "Perdida de validacion no finita.");
    end
    improved = loss < state.BestLoss - minDelta;
    if improved
        state.BestLoss = loss;
        state.BestIteration = iteration;
        state.BadValidations = 0;
    else
        state.BadValidations = state.BadValidations + 1;
    end
    stop = state.BadValidations >= patience;
end
