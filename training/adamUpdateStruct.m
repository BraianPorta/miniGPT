function [parameters, state] = adamUpdateStruct( ...
    parameters, gradients, state, learningRate, beta1, beta2, epsilon)
%ADAMUPDATESTRUCT Actualiza recursivamente una estructura de dlarray.

    state.Iteration = state.Iteration + 1;
    iteration = state.Iteration;

    [parameters, state.FirstMoment, state.SecondMoment] = updateNode( ...
        parameters, gradients, state.FirstMoment, state.SecondMoment, ...
        learningRate, beta1, beta2, epsilon, iteration);
end


function [parameterNode, firstNode, secondNode] = updateNode( ...
    parameterNode, gradientNode, firstNode, secondNode, ...
    learningRate, beta1, beta2, epsilon, iteration)

    names = fieldnames(parameterNode);

    for index = 1:numel(names)
        name = names{index};

        if isstruct(parameterNode.(name))
            [parameterNode.(name), firstNode.(name), secondNode.(name)] = ...
                updateNode( ...
                    parameterNode.(name), gradientNode.(name), ...
                    firstNode.(name), secondNode.(name), ...
                    learningRate, beta1, beta2, epsilon, iteration);
        else
            gradient = gradientNode.(name);

            firstNode.(name) = beta1 .* firstNode.(name) ...
                + (1-beta1) .* gradient;
            secondNode.(name) = beta2 .* secondNode.(name) ...
                + (1-beta2) .* gradient.^2;

            firstCorrected = firstNode.(name) ./ (1-beta1^iteration);
            secondCorrected = secondNode.(name) ./ (1-beta2^iteration);

            parameterNode.(name) = parameterNode.(name) ...
                - learningRate .* firstCorrected ...
                ./ (sqrt(secondCorrected) + epsilon);
        end
    end
end
