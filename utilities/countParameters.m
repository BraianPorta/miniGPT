function total = countParameters(parameters)
    total = 0;
    for name = string(fieldnames(parameters)).'
        value = parameters.(name);
        if isstruct(value), total = total+countParameters(value);
        else, total = total+numel(value); end
    end
end
