function tensor = readSafeTensor(filename, name)
%READSAFETENSOR Lector F32 little-endian; no ejecuta pickle ni codigo externo.
% Devuelve la forma declarada (row-major en disco -> column-major MATLAB).
    fid = fopen(filename,"rb","ieee-le");
    if fid < 0, error("miniGPT:MissingWeights","No se encuentra %s",filename); end
    cleanup = onCleanup(@() fclose(fid));
    headerSize = fread(fid,1,"uint64=>double");
    if isempty(headerSize) || headerSize < 2 || headerSize > 1e7
        error("miniGPT:InvalidSafeTensor","Cabecera safetensors invalida.");
    end
    headerBytes = fread(fid,headerSize,"*uint8").';
    if numel(headerBytes) ~= headerSize, error("miniGPT:TruncatedWeights","Cabecera incompleta."); end
    header = jsondecode(native2unicode(headerBytes,"UTF-8"));
    candidates = [string(name), "transformer."+string(name)];
    found = false;
    for candidate = candidates
        key = matlab.lang.makeValidName(char(candidate));
        if isfield(header,key), entry = header.(key); found = true; break; end
    end
    if ~found, error("miniGPT:MissingTensor","Tensor no encontrado: %s",name); end
    if string(entry.dtype) ~= "F32"
        error("miniGPT:UnsupportedDType","Se requieren pesos F32, no %s.",entry.dtype);
    end
    shape = double(entry.shape(:).');
    offsets = double(entry.data_offsets(:));
    count = prod(shape);
    info = dir(filename);
    if numel(offsets) ~= 2 || offsets(1)<0 || ...
            offsets(2)-offsets(1) ~= 4*count || 8+headerSize+offsets(2)>info.bytes
        error("miniGPT:InvalidSafeTensor","Rango o forma incoherente: %s",name);
    end
    if fseek(fid,8+headerSize+offsets(1),'bof') ~= 0
        error("miniGPT:TruncatedWeights","No se puede leer %s",name);
    end
    raw = fread(fid,count,"single=>single");
    if numel(raw) ~= count, error("miniGPT:TruncatedWeights","Tensor incompleto: %s",name); end
    if numel(shape) == 1
        tensor = raw;
    else
        tensor = permute(reshape(raw,fliplr(shape)),numel(shape):-1:1);
    end
end
