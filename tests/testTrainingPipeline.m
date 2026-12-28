function tests = testTrainingPipeline
    tests = functiontests(localfunctions);
end

function setupOnce(testCase)
    root = fileparts(fileparts(mfilename('fullpath')));
    addpath(root); setup_project();
    rng(7,'twister');
    c.vocabSize = 12; c.contextSize = 8; c.embeddingDim = 16;
    c.numHeads = 4; c.numLayers = 2; c.hiddenDim = 32;
    c.dropout = 0.1; c.attentionDropout = 0.1;
    testCase.TestData.config = c;
    testCase.TestData.parameters = initializeMiniGPT(c);
end

function testUniformLoss(testCase)
    logits = dlarray(zeros(5,3,2,'single'));
    loss = causalCrossEntropy(logits,ones(3,2,'uint32'));
    verifyEqual(testCase,double(extractdata(loss)),log(5),'AbsTol',1e-6);
end

function testCausalMask(testCase)
    c = testCase.TestData.config; p = testCase.TestData.parameters;
    a = uint32([1;2;3;4;5]); b = a; b(end) = 8;
    za = extractdata(miniGPTForward(p,a,c,false));
    zb = extractdata(miniGPTForward(p,b,c,false));
    verifyEqual(testCase,za(:,1:4),zb(:,1:4),'AbsTol',single(1e-6));
end

function testGradientsAndParameterUpdate(testCase)
    c = testCase.TestData.config; p = testCase.TestData.parameters;
    [loss,g] = dlfeval(@miniGPTLoss,p,uint32([1;2;3]),uint32([2;3;4]),c);
    verifyTrue(testCase,isfinite(double(extractdata(loss))));
    verifyTrue(testCase,allFinite(g));
    state = initializeAdamState(p);
    updated = adamUpdateStruct(p,g,state,1e-3,0.9,0.95,1e-8);
    verifyGreaterThan(testCase,max(abs(extractdata(updated.TokenEmbedding-p.TokenEmbedding)),[],'all'),single(0));
end

function testSamplingNeverCrossesDocuments(testCase)
    documents = {uint32(1:10),uint32(101:110)};
    [x,y] = getRandomMiniBatch(documents,4,50);
    verifyEqual(testCase,y-x,ones(4,50,'uint32'));
    verifyTrue(testCase,all(all(x<=10) | all(x>=101)));
end

function testEvaluationDeterministicAndTokenWeighted(testCase)
    c = testCase.TestData.config; p = testCase.TestData.parameters;
    docs = {uint32([1 2 3 4]),uint32([3 2 1])};
    before = rng;
    a = evaluateMiniGPT(p,docs,c,2);
    after = rng;
    b = evaluateMiniGPT(p,docs,c,2);
    verifyEqual(testCase,a,b);
    verifyEqual(testCase,before,after);
    verifyEqual(testCase,a.TokenCount,5); % Incluye la cola de longitud uno.
    l1 = causalCrossEntropy(miniGPTForward(p,uint32([1;2]),c,false),uint32([2;3]));
    l2 = causalCrossEntropy(miniGPTForward(p,uint32(3),c,false),uint32(4));
    l3 = causalCrossEntropy(miniGPTForward(p,uint32([3;2]),c,false),uint32([2;1]));
    expected = (2*double(extractdata(l1))+double(extractdata(l2))+2*double(extractdata(l3)))/5;
    verifyEqual(testCase,a.Loss,expected,'AbsTol',1e-7);
end

function testPatienceCountsValidationsAndResets(testCase)
    s = struct('BestLoss',Inf,'BestIteration',0,'BadValidations',0);
    [s,improved,stop] = updateEarlyStopping(s,0.8,50,3,1e-4);
    verifyTrue(testCase,improved); verifyFalse(testCase,stop);
    s = updateEarlyStopping(s,0.81,100,3,1e-4);
    [s,improved,stop] = updateEarlyStopping(s,0.72,150,3,1e-4);
    verifyTrue(testCase,improved); verifyFalse(testCase,stop);
    verifyEqual(testCase,s.BadValidations,0);
    for iteration = [200 250 300]
        [s,~,stop] = updateEarlyStopping(s,0.73,iteration,3,1e-4);
    end
    verifyTrue(testCase,stop); verifyEqual(testCase,s.BestIteration,150);
end

function testRestoresInitialBestAndTrimsHistory(testCase)
    c = testCase.TestData.config; p = testCase.TestData.parameters;
    folder = string(tempname); mkdir(folder);
    cleanup = onCleanup(@() rmdir(folder,'s'));
    options = defaultTrainingOptions("mini",folder);
    options.maxIterations = 10; options.sequenceLength = 3;
    options.miniBatchSize = 2; options.validationFrequency = 2;
    options.validationPatience = 2; options.validationMinDelta = 1e6;
    options.checkpointEvery = 0;
    docs = {uint32([1 2 3 4 5 6 7])};
    [best,h] = trainMiniGPT(p,docs,c,options,docs);
    verifyEqual(testCase,h.Iteration,(1:4).');
    verifyEqual(testCase,h.ValidationIteration,[0;2;4]);
    verifyEqual(testCase,h.BestIteration,0);
    verifyEqual(testCase,h.StopReason,"validationPatience");
    verifyEqual(testCase,extractdata(best.TokenEmbedding),extractdata(p.TokenEmbedding));
end

function testByteTokenizerUTF8AndLF(testCase)
    root = setup_project();
    t = trainByteBPE(fullfile(root,'data','train.txt'),15,2);
    text = "Árbol, niño, energía y 中文.";
    ids = encodeText(text,t,true,true);
    verifyEqual(testCase,decodeByteBPE(ids,t),text);
    file = string(tempname)+".txt";
    cleanup = onCleanup(@() delete(file));
    writeTextUTF8(file,"uno"+sprintf('\r\n')+"dos"+sprintf('\r'));
    verifyEqual(testCase,readTextUTF8(file),"uno"+newline+"dos"+newline);
end

function testSafeTensorRowMajorAndPrefix(testCase)
    filename = string(tempname)+".safetensors";
    cleanup = onCleanup(@() delete(filename));
    header = '{"transformer.wte.weight":{"dtype":"F32","shape":[2,3],"data_offsets":[0,24]}}';
    fid = fopen(filename,'wb','ieee-le');
    fwrite(fid,uint64(numel(header)),'uint64'); fwrite(fid,uint8(header),'uint8');
    fwrite(fid,single(1:6),'single'); fclose(fid);
    verifyEqual(testCase,readSafeTensor(filename,"wte.weight"),single([1 2 3;4 5 6]));
end

function testSamplingAndSuppressedTokens(testCase)
    verifyEqual(testCase,sampleFromLogits([0;3;-Inf],0.8,1),uint32(2));
    verifyError(testCase,@() sampleFromLogits([-Inf;-Inf],1,2),"miniGPT:InvalidLogits");
end

function result = allFinite(node)
    result = true;
    for name = string(fieldnames(node)).'
        value = node.(name);
        if isstruct(value), result = result && allFinite(value);
        else, result = result && all(isfinite(extractdata(value)),'all'); end
    end
end
