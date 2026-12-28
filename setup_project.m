function projectRoot = setup_project()
%SETUP_PROJECT Anade solo codigo, nunca caches o resultados.
    projectRoot = fileparts(mfilename("fullpath"));
    folders = ["model", "tokenizer", "training", "generation", ...
        "experiments", "pretrained", "utilities", "tests"];
    for folder = folders
        addpath(fullfile(projectRoot, folder));
    end
end
