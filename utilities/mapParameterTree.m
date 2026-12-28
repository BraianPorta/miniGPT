function output = mapParameterTree(input, operation)
    output = struct;
    names = fieldnames(input);
    for k = 1:numel(names)
        name = names{k};
        if isstruct(input.(name))
            output.(name) = mapParameterTree(input.(name), operation);
        else
            output.(name) = operation(input.(name));
        end
    end
end
