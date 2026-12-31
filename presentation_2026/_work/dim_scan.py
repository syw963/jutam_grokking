import tarfile,glob,re,collections,json,hashlib,sys
from concurrent.futures import ProcessPoolExecutor
def one(f):
    e=re.match(r'E\d+[a-z]?',f.split('/')[-1])[0]; out={}
    t=tarfile.open(f)
    for m in t:
        if not m.isfile(): continue
        p=m.name.strip('./').split('/')
        i=next((i for i,c in enumerate(p) if re.search(r'_s\d+$',c)),None)
        if i is None or i==len(p)-1: continue
        r=out.setdefault('/'.join(p[:i+1]),{'e':e,'files':[]}); r['files'].append(p[-1])
        if p[-1].endswith(('.json','.csv','.jsonl')) and m.size<3e6:
            b=t.extractfile(m).read()
            if 'config' in p[-1]: r['cfg']=json.loads(b)
            else: r.setdefault('h',{})[p[-1]]=hashlib.md5(b).hexdigest()
            if 'summary' in p[-1] or 'result' in p[-1]:
                try: r['sum']=json.loads(b)
                except Exception: pass
    return out
if __name__=='__main__':
    fs=sorted(glob.glob('results/*.tgz')); A=[]
    with ProcessPoolExecutor(6) as ex:
        for f,o in zip(fs,ex.map(one,fs)):
            for k,v in o.items(): v['path']=k; v['tar']=f; A.append(v)
    json.dump(A,open(sys.argv[1] if len(sys.argv)>1 else 'runs.json','w'))
    print(len(A),collections.Counter(tuple(sorted(a['files'])) for a in A).most_common(5)); print(json.dumps(A[5])[:1800])
    H=collections.defaultdict(list)
    for a in A:
        if a.get('h'): H[tuple(sorted(a['h'].items()))].append((a['e'],a['path']))
    print('unique content',len(H),'no hash',sum(not a.get('h') for a in A)); d=[v for v in H.values() if len({x[0] for x in v})>1]; print('content dup across E',len(d),d[:4])
