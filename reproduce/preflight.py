"""Structural smoke checks, data audit, and optional one-batch CUDA probe; never fit."""
import bootstrap
from bootstrap import ROOT,np,torch,pd,pywt
import argparse,traceback,sys,tempfile
from pathlib import Path
from types import SimpleNamespace
from runtime import *
from variants import make_mqst,mask_branch,Baseline,STIDGCNAdapter
from lib.load_dataset import load_st_dataset
from lib.dataloader import _make_time_features
from lib.normalization import StandardScaler

def smoke(device='cpu'):
    torch.set_num_threads(2);seed_all(2021);report=[]
    args=SimpleNamespace(lag=12,horizon=4,num_nodes=7,channels=8,heads=2,dependency_dim=8,
        wave='db1',level=1,K=3,pim_d=1,steps_per_day=24,dropout=0.,MLP_layer=1,layers=1)
    stamps=torch.zeros(2,12,7,3,device=device);stamps[...,0]=torch.randn(2,12,7,device=device)
    stamps[...,1]=torch.arange(12,device=device)[None,:,None]/24
    variants=['Full','w/o TFD','w/o DEKND','w/o LGCDGC','w/o DGCN','w/o SConv','w/o Trend-MLP','Sum Fusion','Concat-MLP','Gated Fusion','Directed Top-K','Symmetric Top-K']
    for variant in variants:
        m=make_mqst(args,variant).to(device);out=m(stamps[...,:1].permute(0,3,2,1),stamps)[0]
        assert out.shape==(2,4,7,1) and torch.isfinite(out).all()
        out.square().mean().backward()
        assert m.readout[0].weight.grad is not None
        if variant=='w/o LGCDGC':
            _,g,l,_=m(stamps[...,:1].permute(0,3,2,1),stamps)
            assert torch.allclose(g.sum(-1),torch.ones_like(g[...,0]),atol=1e-6)
            assert torch.allclose(l.sum(-1),torch.ones_like(l[...,0]),atol=1e-6)
        if variant=='Full':
            assert m.deknd.current_projection.weight.grad is None and m.deknd.history_projection.weight.grad is None
            m.eval()
            base=m(stamps[...,:1].permute(0,3,2,1),stamps)[0]
            for index in range(4):
                h=mask_branch(m,index);masked=m(stamps[...,:1].permute(0,3,2,1),stamps)[0];h.remove()
                assert masked.shape==base.shape and torch.isfinite(masked).all()
            assert torch.equal(base,m(stamps[...,:1].permute(0,3,2,1),stamps)[0])
        report.append(dict(model=variant,forward=True,backward=True))
    for horizon in (1,4,8,12):
        args.horizon=horizon;args.device=device
        model=STIDGCNAdapter(args,dict(channels=4,dropout=0.)).to(device)
        for batch in (1,2):
            out=model(stamps[:batch],None);assert out.shape==(batch,horizon,7,1) and torch.isfinite(out).all()
            out.square().mean().backward()
        report.append(dict(model='STIDGCN',horizon=horizon,forward=True,backward=True))
    cfg=read(ROOT/'configs/protocol.json')['baseline'];cfg.update(d_model=16,d_ff=32,e_layers=1,d_layers=1,dropout=0.,num_kernels=2)
    args.lag=96;args.horizon=96
    x=torch.zeros(2,96,7,3,device=device);x[...,0]=torch.randn(2,96,7,device=device)
    x[...,1]=torch.arange(96,device=device)[None,:,None].remainder(24)/24;y=x.clone()
    for name in ['iTransformer','Crossformer','TimesNet','Autoformer','FEDformer']:
        m=Baseline(args,cfg,name).to(device);out=m(x,y)
        assert out.shape==(2,96,7,1) and torch.isfinite(out).all(),name
        out.square().mean().backward()
        assert any(p.grad is not None for p in m.parameters())
        m.eval();a=m(x,y);changed=y.clone();changed[...,0]+=999
        assert torch.allclose(a,m(x,changed),atol=0,rtol=0), 'Future target leakage: '+name
        report.append(dict(model=name,forward=True,backward=True,no_future_value_leakage=True))
    acc=MetricAccumulator(2);p=np.array([[[[2.]],[[3.]]],[[[1.]],[[5.]]]])
    t=np.array([[[[0.]],[[1.]]],[[[2.]],[[3.]]]])
    acc.add(p[:1],t[:1]);acc.add(p[1:],t[1:]);v=acc.result()['overall']
    assert np.isclose(v['mae'],1.75) and np.isclose(v['mse'],3.25)
    assert np.isclose(v['mape_percent'],100*(2+.5+2/3)/3)
    return dict(checks=report,streaming_metrics=True,gradient_limitation_confirmed=True,mask_restoration=True,
        note='Small generated tensors; backward only, no optimizer step, no formal fit; not GPU performance evidence.')

def audit_data(server):
    rows=[];datasets=read(ROOT/'configs/datasets.json')
    manifest=read(ROOT/'configs/data_manifest.json') if (ROOT/'configs/data_manifest.json').exists() else {}
    jobs=read(ROOT/'configs/experiments.json')
    for name,ds in datasets.items():
        job=next(j for j in jobs if j['dataset']==name);args,cfg,protocol=resolve(job,server)
        row=dict(dataset=name,relative_path=ds['path'])
        try:
            raw=load_st_dataset(args);length=len(raw);a=length-2*int(.2*length);b=length-int(.2*length)
            if raw.shape[1]!=ds['nodes']:raise ValueError('Unexpected node count')
            stamps=_make_time_features(length,raw.shape[1],args.steps_per_day,getattr(args,'timestamps',None),args.start_time)
            windows={j['id']:[end-start-j['history']-j['horizon']+1 for start,end in [(0,a),(a,b),(b,length)]] for j in jobs if j['dataset']==name and j['group']=='main'}
            if min(v for values in windows.values() for v in values)<1:raise ValueError('Empty split windows')
            scale=StandardScaler.fit(raw[:a],args.column_wise).metadata()
            row.update(status='PASS',sha256=digest(args.data_path),shape=list(raw.shape),finite=True,zero_fraction=float((raw==0).mean()),
                split_boundaries=[0,a,b,length],normalization=scale['mode'],train_mean=scale['mean'],train_std=scale['std'],windows=windows,
                time_origin='file' if hasattr(args,'timestamps') else 'relative_Monday_00:00',wave=args.wave,level=args.level if hasattr(args,'level') else 1,
                boundary_mode='symmetric',K=args.K,steps_per_day=args.steps_per_day)
            if name in manifest and row['sha256']!=manifest[name]['sha256']:raise ValueError('File SHA256 differs from audited source data')
            if hasattr(args,'timestamps'):
                ts=args.timestamps;row['timestamps']=dict(first=str(ts[0]),last=str(ts[-1]),duplicates=int(ts.duplicated().sum()),
                    irregular_intervals=int((np.diff(ts.asi8)!=pd.Timedelta(days=1).value//args.steps_per_day).sum()))
        except Exception as e:row.update(status='FAIL',error=str(e))
        rows.append(row);print(name,row['status'],flush=True)
    return rows

def probe(server,ids):
    if not torch.cuda.is_available():raise RuntimeError('CUDA unavailable')
    results=[]
    for ident in ids:
        job=next(j for j in read(ROOT/'configs/experiments.json') if j['id']==ident)
        try:
            args,cfg,protocol,loaded=prepare(job,server);seed_all(2021);m=construct(job,args,cfg)
            x,y=next(iter(loaded[0]));x=x.to(args.device);y=y.to(args.device)
            torch.cuda.reset_peak_memory_stats();pred=predict(m,job,x,y);objective(pred,y,loaded[3],cfg).backward();torch.cuda.synchronize()
            results.append(dict(id=ident,status='PASS',peak_allocated_mib=torch.cuda.max_memory_allocated()/2**20,batch=cfg['batch_size']))
            del pred,m,x,y,loaded
        except Exception as e:results.append(dict(id=ident,status='FAIL',error=str(e)))
        torch.cuda.empty_cache()
    return results

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--server',default='configs/server.json')
    p.add_argument('--smoke',action='store_true');p.add_argument('--data',action='store_true')
    p.add_argument('--probe',help='Comma-separated IDs, one real-data forward/backward only; no optimizer updates')
    p.add_argument('--report',default='validation/preflight.json');a=p.parse_args()
    result=dict(python=sys.version,torch=torch.__version__,numpy=np.__version__,cuda_available=torch.cuda.is_available(),formal_training=False)
    if a.smoke:result['smoke']=smoke()
    if a.data:result['data']=audit_data(read(a.server))
    if a.probe:result['gpu_probe']=probe(read(a.server),a.probe.split(','))
    write(a.report,result)
    if any(r['status']=='FAIL' for k in ('data','gpu_probe') for r in result.get(k,[])):raise SystemExit(1)
    print('Saved:',a.report)
if __name__=='__main__':main()
