import json,collections
A=json.load(open('runs.json')); D={}
for a in A:
    if a.get('sum') is None or 'cfg' not in a: continue
    D[(a['e'],a['path'])]=a
print('completed unique (exp,path)',len(D))
h=collections.Counter(a['h']['metrics.csv'] for a in D.values()); print('unique metrics',len(h),'dups',sum(v-1 for v in h.values()))
R=[]
for (e,p),a in D.items():
    c=a['cfg'];s=a['sum']
    R.append(dict(e=e,rule=c['rule'],spec=c['rule_spec'],n=c['n'],m=c['m'],N=s['train_sets'],wd=c['wd'],model=c['model'],d=c['d'],L=c['layers'],seed=c['seed'],gen=s['t_gen'] is not None,noise=int('noise.json' in a['files']),lr=c['lr'],loss=c.get('loss'),ne=c.get('noise'),mask=c.get('train_mask') or 0))
json.dump(R,open('R.json','w'))
for k in ('rule','n','m','wd','model','d','L','seed','noise','lr','loss','gen','e'): 
    c=collections.Counter(str(r[k]) for r in R); print(k,len(c),c.most_common(34))
print('N',len({r['N'] for r in R})); print('uniq configs',len({tuple(str(v) for k,v in r.items() if k not in('e','gen')) for r in R}))
