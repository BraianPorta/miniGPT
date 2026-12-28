function writeTextUTF8(filename, text)
    fid = fopen(filename, "wb");
    if fid < 0, error("miniGPT:WriteFailed", "No se puede escribir %s", filename); end
    cleanup = onCleanup(@() fclose(fid));
    fwrite(fid, unicode2native(char(text), "UTF-8"), "uint8");
end
