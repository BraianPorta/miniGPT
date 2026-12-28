function [gradients, globalNorm] = clipGradients(gradients, maximumNorm)
%CLIPGRADIENTS Recorte por norma global.

    squaredNorm = sumSquares(gradients);
    globalNorm = sqrt(squaredNorm);

    scale = min(single(1), single(maximumNorm) ./ ...
        (globalNorm + single(1e-6)));

    gradients = multiplyTree(gradients, scale);
end


function result = sumSquares(node)
    result = [];
    names = fieldnames(node);

    for index = 1:numel(names)
        value = node.(names{index});
        if isstruct(value), term = sumSquares(value);
        else, term = sum(value.^2, "all"); end
        if isempty(result), result = term; else, result = result + term; end
    end
end


function output = multiplyTree(input, scale)
    output = struct;
    names = fieldnames(input);

    for index = 1:numel(names)
        name = names{index};
        value = input.(name);

        if isstruct(value)
            output.(name) = multiplyTree(value, scale);
        else
            output.(name) = value .* scale;
        end
    end
end
