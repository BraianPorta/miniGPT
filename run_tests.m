function results = run_tests()
%RUN_TESTS Pruebas CPU pequenas; no descarga ni carga los pesos GPT-2.
    root = setup_project();
    results = runtests(fullfile(root,"tests"));
    disp(table(results));
    assert(~isempty(results) && all([results.Passed]),"Hay pruebas fallidas o incompletas.");
end
