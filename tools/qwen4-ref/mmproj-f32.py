# mmproj-f32.py IN OUT: the picture part with every weight in f32 (PYTHONPATH=LLAMA/gguf-py), for mm-dump: half-precision weights make ggml round the activations
import sys
import numpy as np
from gguf import GGUFReader,GGUFWriter,GGMLQuantizationType,GGUFValueType
r=GGUFReader(sys.argv[1]); w=GGUFWriter(sys.argv[2],'clip')
for k,f in r.fields.items():
    if k.startswith('GGUF.') or k in('general.architecture',): continue
    v=f.contents(); t=f.types[0]
    if t==GGUFValueType.ARRAY: w.add_key_value(k,v,t,sub_type=f.types[-1])
    else: w.add_key_value(k,0 if k=='general.file_type' else v,t)
for t in r.tensors:
    w.add_tensor(t.name,np.array(t.data,dtype=np.float32))
w.write_header_to_file(); w.write_kv_data_to_file(); w.write_tensors_to_file(); w.close()
