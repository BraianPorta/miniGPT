function ids = encodeText(text, tokenizer, addBOS, addEOS)
    if nargin < 3, addBOS = false; end
    if nargin < 4, addEOS = false; end
    if string(tokenizer.type) == "gpt2"
        ids = encodeGPT2(text, tokenizer, addBOS, addEOS);
    else
        ids = encodeByteBPE(text, tokenizer, addBOS, addEOS);
    end
end
