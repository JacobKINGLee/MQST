"""Collect immutable result files and paired, time-dependence-aware statistics."""
import bootstrap
from bootstrap import ROOT,np
import argparse,csv,math
from pathlib import Path
from runtime import read,write

def csv_write(path,rows,fields):
    with Path(path).open('w',newline='',encoding='utf-8-sig') as f:
        writer=csv.DictWriter(f,fieldnames=fields);writer.writeheader();writer.writerows(rows)

def collect(root):
    jobs=read(ROOT/'configs/experiments.json');rows=[];summary=[]
    for job in jobs:
        source=job.get('alias_of',job['id']);numbers=[]
        for seed in range(2021,2026):
            path=root/source/f'seed_{seed}/test_metrics.json'
            row=dict(id=job['id'],source_id=source,dataset=job['dataset'],model=job['model'],variant=job['variant'],horizon=job['horizon'],seed=seed,
                scale=job['reported_scale'],mae='',mse='',rmse='',mape_percent='',evidence='')
            if path.exists():
                result=read(path)
                if result['reported_scale']!=job['reported_scale']:raise ValueError('Scale mismatch')
                metrics=result[job['reported_scale']]['overall'];row.update(metrics,evidence=str(path));numbers.append(metrics)
            rows.append(row)
        for metric in ['mae','mse','rmse','mape_percent']:
            values=[v[metric] for v in numbers if v[metric] is not None]
            summary.append(dict(id=job['id'],metric=metric,n=len(values),mean=float(np.mean(values)) if len(values)==5 else '',
                sd=float(np.std(values,ddof=1)) if len(values)==5 else '',status='complete_5' if len(values)==5 else 'pending'))
    out=root/'collected';out.mkdir(parents=True,exist_ok=True)
    csv_write(out/'seed_results.csv',rows,list(rows[0]));csv_write(out/'mean_sd.csv',summary,list(summary[0]))
    auxiliary=[]
    def add(group,id,seed,metric,value,evidence):auxiliary.append(dict(group=group,id=id,seed_or_repeat=seed,metric=metric,value=value,evidence=str(evidence)))
    for path in sorted((root/'diagnostics').glob('I*.json')):
        r=read(path)
        for metric in ('normalized_BRI_entropy','global_probability_mass','local_probability_mass'):add('interpretation',r['id'],r['seed'],metric,r[metric],path)
    for path in sorted((root/'efficiency').glob('E*.json')):
        r=read(path)
        if r['status']!='PASS':add('efficiency',r['id'],'','status',r['status'],path);continue
        for row in r['rows']:
            for metric in ('milliseconds_per_batch','peak_allocated_mib','peak_reserved_mib'):add('efficiency',r['id'],row['repeat'],row['mode']+'_'+metric,row[metric],path)
    for path in sorted((root/'synthetic').glob('seed_*/results.json')):
        for r in read(path)['rows']:
            for metric in ('mae','mse','diagonal_response_share'):add('synthetic',r['id'],r['seed'],metric,r[metric],path)
            matrix=np.asarray(r['response_matrix_factor_by_branch'])
            values=matrix[r['factor']] if 'factor' in r else np.diag(matrix)
            for branch,value in zip(('LL','LG','HL','HG'),values):add('synthetic',r['id'],r['seed'],branch+'_response',float(value),path)
    csv_write(out/'auxiliary_results.csv',auxiliary,['group','id','seed_or_repeat','metric','value','evidence'])

def hac_test(d,horizon):
    d=np.asarray(d,dtype=np.float64);n=len(d);center=d-d.mean()
    lag=min(n-2,max(horizon-1,int(np.floor(4*(n/100)**(2/9)))))
    longvar=float(center@center/n)
    for k in range(1,lag+1):longvar+=2*(1-k/(lag+1))*float(center[k:]@center[:-k]/n)
    if longvar<=0:return dict(dm=None,p=None,hac_lag=lag,reason='zero/nonpositive long-run variance')
    stat=float(d.mean()/np.sqrt(longvar/n));p=math.erfc(abs(stat)/np.sqrt(2))
    return dict(dm=stat,p=p,hac_lag=lag,reason=None)

def block_ci(d,horizon,seed=2021,reps=2000):
    n=len(d);length=min(n,max(horizon,int(np.ceil(n**(1/3)))))
    rng=np.random.default_rng(seed);means=np.empty(reps);blocks=math.ceil(n/length)
    # Circular moving blocks preserve paired forecast-origin dependence.
    for i in range(reps):
        starts=rng.integers(0,n,size=blocks);idx=((starts[:,None]+np.arange(length))%n).reshape(-1)[:n]
        means[i]=np.mean(d[idx])
    return dict(ci_low=float(np.quantile(means,.025)),ci_high=float(np.quantile(means,.975)),block_length=length,bootstrap_replicates=reps)

def compare_pair(root,left,right,metric):
    aa=[];bb=[];reference=None
    for seed in range(2021,2026):
        paths=[root/j/f'seed_{seed}' for j in (left,right)]
        configs=[read(p/'config.json') for p in paths]
        if configs[0]['data_sha256']!=configs[1]['data_sha256']:raise ValueError('Data digest mismatch')
        if configs[0].get('normalization')!=configs[1].get('normalization'):raise ValueError('Normalization mismatch')
        if configs[0]['protocol']!=configs[1]['protocol']:raise ValueError('Protocol mismatch')
        arrays=[np.load(p/'origin_losses.npz',allow_pickle=False) for p in paths]
        if not np.array_equal(arrays[0]['origin'],arrays[1]['origin']):raise ValueError('Unpaired test origins')
        if reference is None:reference=arrays[0]['origin'].copy()
        elif not np.array_equal(reference,arrays[0]['origin']):raise ValueError('Seed origins differ')
        aa.append(arrays[0][metric]);bb.append(arrays[1][metric])
        for array in arrays:array.close()
    # Five seed loss vectors are averaged per origin, never concatenated as 5*n independent samples.
    aa=np.asarray(aa);bb=np.asarray(bb);d=(aa-bb).mean(0)
    return d,(aa-bb).mean(1)

def statistics(root):
    jobs=read(ROOT/'configs/experiments.json');rows=[]
    for left in [j for j in jobs if j['group']=='main']:
        key=next(j for j in jobs if j['group']=='competitor' and j['dataset']==left['dataset'] and j['horizon']==left['horizon'])
        right=key.get('alias_of',key['id']);metric='mse' if left['history']==96 else 'mae'
        d,seed_delta=compare_pair(root,left['id'],right,metric)
        row=dict(id='D'+left['id'][1:],left=left['id'],right=right,loss=metric,n_origins=len(d),horizon=left['horizon'],
            delta=float(d.mean()),seed_delta_mean=float(seed_delta.mean()),seed_delta_sd=float(seed_delta.std(ddof=1)),
            scope='time uncertainty conditional on the five fitted seed models; not independent seed replication',
            short_series_warning=len(d)<5*left['horizon'])
        row.update(hac_test(d,left['horizon']),**block_ci(d,left['horizon']));rows.append(row)
    # Fixed family of 38 primary comparisons; fail rather than silently drop unavailable comparisons.
    ordered=sorted((r['p'],i) for i,r in enumerate(rows) if r['p'] is not None);last=0.
    for rank,(p,i) in enumerate(ordered):
        last=max(last,min(1.,(len(rows)-rank)*p));rows[i]['p_holm']=last
    for r in rows:r.setdefault('p_holm',None)
    write(root/'collected/statistics.json',rows)
    csv_write(root/'collected/statistics.csv',rows,list(rows[0]))

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('action',choices=['collect','stats']);p.add_argument('--server',default='configs/server.json');a=p.parse_args()
    root=Path(read(a.server)['output_root'])
    if a.action=='collect':collect(root)
    else:
        (root/'collected').mkdir(parents=True,exist_ok=True);statistics(root)
if __name__=='__main__':main()
