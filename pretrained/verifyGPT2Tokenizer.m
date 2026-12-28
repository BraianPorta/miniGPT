function verifyGPT2Tokenizer(tokenizer)
%VERIFYGPT2TOKENIZER IDs conocidos del tokenizador GPT-2 y roundtrip UTF-8.
    assert(isequal(encodeGPT2("Hello world",tokenizer,false,false),uint32([15497 996])), ...
        "Los IDs no coinciden con el vocabulario GPT-2 original.");
    assert(isequal(encodeGPT2("hello",tokenizer,false,false),uint32(31374)));
    samples = ["El niño cuida el árbol."," leading  spaces"+newline+"next line", ...
        "中文与UTF-8", "can't won't I'M"];
    for sample = samples
        ids = encodeGPT2(sample,tokenizer,false,false);
        assert(decodeByteBPE(ids,tokenizer)==sample,"Roundtrip GPT-2 incorrecto.");
    end
end
