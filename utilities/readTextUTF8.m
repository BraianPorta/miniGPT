function text = readTextUTF8(filename)
%READTEXTUTF8 Lectura binaria explicita, sin BOM y con saltos LF.
    fid = fopen(filename, "rb");
    if fid < 0, error("miniGPT:FileNotFound", "No se puede leer %s", filename); end
    cleanup = onCleanup(@() fclose(fid));
    bytes = fread(fid, Inf, "*uint8").';
    if numel(bytes) >= 3 && isequal(bytes(1:3), uint8([239 187 191]))
        bytes = bytes(4:end);
    end
    text = string(native2unicode(bytes, "UTF-8"));
    text = replace(text, sprintf('\r\n'), sprintf('\n'));
    text = replace(text, sprintf('\r'), sprintf('\n'));
end
