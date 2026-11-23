import zlib, numpy as np, pyarrow.parquet as pq
from tokenizers import Tokenizer
tk=Tokenizer.from_file('raw/gpt2/tokenizer.json')
pf=pq.ParquetFile('raw/sample/100BT/000_00000.parquet')
print(pf.schema_arrow.names, pf.metadata.num_rows)
N=2**27+1025; out=[]; n=0; docs=0; skipped=0
for b in pf.iter_batches(batch_size=2000,columns=['id','text']):
    ids=b.column('id').to_pylist(); tx=b.column('text').to_pylist()
    keep=[t for i,t in zip(ids,tx) if zlib.crc32(i.encode())%1000>1]
    skipped+=len(ids)-len(keep)
    for e in tk.encode_batch(keep):
        a=np.fromiter(e.ids,dtype=np.uint16); out.append(a); out.append(np.array([50256],np.uint16)); n+=len(a)+1; docs+=1
    if n>=N: break
t=np.concatenate(out)[:N]
print(len(t),docs,skipped,t.max())
np.save('tokens.npy',t); np.save('tokens_8M.npy',t[:2**23])
