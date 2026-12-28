"""Descarga solo metadatos/tokenizador y la cabecera de los pesos (no el modelo)."""
from pathlib import Path
import json, struct, urllib.request

out=Path(__file__).parent/'reference'
out.mkdir(exist_ok=True)
base='https://huggingface.co/openai-community/gpt2/resolve/607a30d783dfa663caf39e06633721c8d4cfcd7e/'
for name in ['config.json','vocab.json','merges.txt']:
    with urllib.request.urlopen(base+name, timeout=30) as response:
        data=response.read(2_000_000)
    (out/name).write_bytes(data)
req=urllib.request.Request(base+'model.safetensors',headers={'Range':'bytes=0-199999'})
with urllib.request.urlopen(req,timeout=40) as response:
    if response.status!=206:
        raise RuntimeError('El servidor no respeta Range; se evita descargar los pesos.')
    data=response.read(200_000)
n=struct.unpack('<Q',data[:8])[0]
if n>len(data)-8: raise RuntimeError('La cabecera supera el limite de lectura.')
header=json.loads(data[8:8+n])
(out/'weights_header.json').write_text(json.dumps(header,indent=2),encoding='utf-8')
print('Vocabulario, fusiones, configuracion y cabecera de pesos descargados.')
print('Keys:',list(header)[:12])
print('wte:',[(k,v) for k,v in header.items() if 'wte' in k])
