"""Shared protocol, data and streaming evaluation. No training on import."""
import bootstrap
from bootstrap import np, torch, ROOT
import hashlib, json, random, sys
from pathlib import Path
from types import SimpleNamespace
from lib.load_dataset import configure_dataset_args
from lib.dataloader import get_dataloader_stamp
from variants import make_mqst, Baseline, STIDGCNAdapter

def read(path): return json.loads(Path(path).read_text(encoding='utf-8-sig'))
def write(path,obj):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    path.write_text(json.dumps(obj,ensure_ascii=False,indent=2,allow_nan=False)+'\n',encoding='utf-8')
def digest(path):
    h=hashlib.sha256()
    with open(path,'rb') as f:
        for block in iter(lambda:f.read(8*1024*1024),b''):h.update(block)
    return h.hexdigest()
def canonical(obj):return hashlib.sha256(json.dumps(obj,sort_keys=True,ensure_ascii=False).encode()).hexdigest()
def seed_all(seed):
    random.seed(seed);np.random.seed(seed);torch.manual_seed(seed)
    if torch.cuda.is_available():torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark=False;torch.backends.cudnn.deterministic=True
    torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
def source_hashes():
    files=list(ROOT.glob('*.py'))+list((ROOT/'core').rglob('*.py'))+[ROOT/'configs/sources.json']
    for folder in ('models','layers','utils'):
        files+=list((ROOT/'vendor/Time-Series-Library'/folder).rglob('*.py'))
    files+=list((ROOT/'vendor/STIDGCN').glob('*.py'))
    return {str(p.relative_to(ROOT)).replace('\\','/'):digest(p) for p in sorted(files)}

def planned_runs(jobs, ids='enabled', seeds=None):
    by_id = {job['id']: job for job in jobs}
    selected = [job for job in jobs if job['enabled']] if ids == 'enabled' else [
        by_id[ident] for ident in dict.fromkeys(ids.split(','))
    ]
    requested = list(dict.fromkeys(map(int, seeds.split(',')))) if seeds else None
    for job in selected:
        if 'alias_of' in job:
            raise ValueError(f"{job['id']} refers to {job['alias_of']}. Use the source ID.")
        if requested is not None and not set(requested).issubset(job['seeds']):
            raise ValueError(f"Seed outside the configuration for {job['id']}")
        for seed in job['seeds'] if requested is None else requested:
            yield job, seed
def resolve(job,server):
    protocol=read(ROOT/'configs/protocol.json');ds=read(ROOT/'configs/datasets.json')[job['dataset']]
    section='mqst' if job['model']=='MQST-Net' else ('stidgcn' if job['model']=='STIDGCN' else 'baseline')
    cfg=dict(protocol[section]);cfg.update(job.get('overrides',{}))
    mode = 'per_variable' if ds['column_wise'] else 'global'
    task = 'long_term' if job['reported_scale'] == 'standardized' else 'short_term'
    if mode != protocol['normalization'][task]:
        raise ValueError(f"Inconsistent normalization for {job['dataset']}")
    path=Path(server['data_root'])/ds['path']
    if not path.exists():path=ROOT/'data_extra'/ds['path']
    args=SimpleNamespace(**cfg,data=job['dataset'],data_path=str(path),lag=job['history'],horizon=job['horizon'],
        num_nodes=ds['nodes'],device=server['device'],val_ratio=.2,test_ratio=.2,column_wise=ds['column_wise'],start_time=ds['start_time'])
    configure_dataset_args(args)
    return args,cfg,protocol
def prepare(job,server):
    args,cfg,protocol=resolve(job,server)
    torch.set_num_threads(server.get('num_threads',4))
    loaders=get_dataloader_stamp(args)
    expected=read(ROOT/'configs/datasets.json')[job['dataset']]['nodes']
    if args.num_nodes!=expected:raise ValueError(f'Node count {args.num_nodes} != configured {expected}')
    if min(len(x.dataset) for x in loaders[:3])<1:raise ValueError('Empty split')
    return args,cfg,protocol,loaders
def construct(job,args,cfg):
    if job['model']=='MQST-Net':model=make_mqst(args,job['variant'])
    elif job['model']=='STIDGCN':model=STIDGCNAdapter(args,cfg)
    else:model=Baseline(args,cfg,job['model'])
    return model.to(args.device)
def predict(model,job,x,y):
    if job['model']=='MQST-Net':return model(x[...,:1].permute(0,3,2,1),x)[0]
    # Hide future target values even from the wrapper. Calendar is exogenous.
    calendar=y.clone();calendar[...,0]=0
    return model(x,calendar)
def objective(pred,y,scaler,cfg):
    if cfg['loss']=='mae_original':return scaler.original_mae(pred,y[...,:1])
    return (pred-y[...,:1]).square().mean()
@torch.no_grad()
def validation(model,job,loader,scaler,cfg,device):
    model.eval();total=0.;n=0
    for x,y in loader:
        x=x.to(device);y=y.to(device);pred=predict(model,job,x,y)
        value=objective(pred,y,scaler,cfg).item()
        if not np.isfinite(value):raise FloatingPointError('Non-finite validation objective')
        total+=value*len(x);n+=len(x)
    return total/n
class MetricAccumulator:
    def __init__(self,horizon):self.totals=np.zeros((horizon,5),dtype=np.float64)
    def add(self,pred,target):
        p=np.asarray(pred,dtype=np.float64);t=np.asarray(target,dtype=np.float64);e=p-t
        if p.shape!=t.shape or not np.isfinite(e).all():raise ValueError('Invalid prediction/target')
        nz=t!=0;ratio=np.zeros_like(e);np.divide(np.abs(e),np.abs(t),out=ratio,where=nz)
        axes=(0,2,3)
        self.totals+=np.stack([np.abs(e).sum(axes),(e**2).sum(axes),
            np.full(e.shape[1],e.shape[0]*e.shape[2]*e.shape[3]),ratio.sum(axes),nz.sum(axes)],-1)
        return np.abs(e).mean((1,2,3)),(e**2).mean((1,2,3))
    @staticmethod
    def metrics(s):
        return dict(mae=float(s[0]/s[2]),mse=float(s[1]/s[2]),rmse=float(np.sqrt(s[1]/s[2])),
                    mape_percent=float(100*s[3]/s[4]) if s[4] else None)
    def result(self):return dict(overall=self.metrics(self.totals.sum(0)),per_horizon=[self.metrics(s) for s in self.totals])
@torch.no_grad()
def evaluate(model,job,loader,scaler,device,outdir,save_predictions=False):
    """Stream metrics; save O(origins) loss vectors for dependence-aware tests."""
    outdir=Path(outdir);outdir.mkdir(parents=True,exist_ok=True);model.eval()
    original=MetricAccumulator(job['horizon']);standard=MetricAccumulator(job['horizon'])
    maes=[];mses=[];seen=0;predfile=None
    if save_predictions:
        predfile=np.lib.format.open_memmap(outdir/'pred_standardized.npy',mode='w+',dtype='float32',
            shape=(len(loader.dataset),job['horizon'],loader.dataset.data.shape[1],1))
    for x,y in loader:
        p=predict(model,job,x.to(device),y.to(device)).cpu().numpy();t=y[...,:1].numpy()
        a,b=standard.add(p,t)
        raw_target=scaler.inverse_transform(t)
        # The scaler broadcasts on the node axis of [batch, horizon, node, 1].
        # Restore exact original zeros for the MAPE denominator mask.
        normalized_zero=scaler.transform(np.zeros((1,1,t.shape[-2],1),dtype=t.dtype))
        raw_target[t==normalized_zero]=0
        ar,br=original.add(scaler.inverse_transform(p),raw_target)
        maes.append(ar if job['reported_scale']=='original' else a)
        mses.append(br if job['reported_scale']=='original' else b)
        if predfile is not None:predfile[seen:seen+len(x)]=p
        seen+=len(x)
    if predfile is not None:predfile.flush()
    origins=np.arange(seen,dtype=np.int64)+loader.dataset.start_offset+job['history']
    np.savez_compressed(outdir/'origin_losses.npz',origin=origins,mae=np.concatenate(maes),mse=np.concatenate(mses))
    result=dict(original=original.result(),standardized=standard.result(),reported_scale=job['reported_scale'],
        normalization=scaler.metadata(),
        origins=seen,horizon=job['horizon'],mape_unit='percent',aggregation='all origins, steps, nodes',
        zero_policy='all included except zero MAPE denominators')
    write(outdir/'test_metrics.json',result);return result
