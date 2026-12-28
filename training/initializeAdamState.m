function state = initializeAdamState(parameters)
%INITIALIZEADAMSTATE Crea primer y segundo momento con la misma estructura.

    state.FirstMoment = mapParameters(parameters, @zerosLike);
    state.SecondMoment = mapParameters(parameters, @zerosLike);
    state.Iteration = 0;
end


function output = zerosLike(value)
    raw = extractdata(value);
    output = dlarray(zeros(size(raw), "like", raw));
end


function output = mapParameters(input, operation)
    output = struct;
    names = fieldnames(input);

    for index = 1:numel(names)
        name = names{index};
        value = input.(name);

        if isstruct(value)
            output.(name) = mapParameters(value, operation);
        else
            output.(name) = operation(value);
        end
    end
end
