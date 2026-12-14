"""Dry-run by default. Training and held-out evaluation are separate commands."""
import bootstrap
from bootstrap import ROOT,torch,np
import argparse,time,sys,platform
from pathlib import Path
from runtime import *
from variants import mask_branch

def fit(model,job,loaders,scaler,args,cfg,out):
    train,val=loaders
    opt=torch.optim.Adam(model.parameters(),lr=cfg['learning_rate'],weight_decay=cfg.get('weight_decay',0))
    patience,factor=(24,.3) if job['model'] in ('MQST-Net','STIDGCN') else (4,.5)
    scheduler=torch.optim.lr_scheduler.ReduceLROnPlateau(opt,patience=patience,factor=factor,threshold=0,eps=0)
    effective=cfg['effective_batch_size'];micro=cfg['batch_size']
    if effective%micro:raise ValueError('effective_batch_size must be divisible by batch_size')
    best=float('inf');bad=0;history=[]
    for epoch in range(1,cfg['epochs']+1):
        started=time.perf_counter();model.train();opt.zero_grad(set_to_none=True);pending=0;seen=0;total=0.
        for batch_index,(x,y) in enumerate(train):
            x=x.to(args.device);y=y.to(args.device);pred=predict(model,job,x,y)
            loss=objective(pred,y,scaler,cfg)
            if not torch.isfinite(loss):raise FloatingPointError('Non-finite training loss')
            # Sum per-sample gradients, normalize by actual accumulated sample count.
            (loss*len(x)).backward();pending+=len(x);seen+=len(x);total+=loss.item()*len(x)
            if pending>=effective or batch_index==len(train)-1:
                for p in model.parameters():
                    if p.grad is not None:p.grad.div_(pending)
                opt.step();opt.zero_grad(set_to_none=True);pending=0
        value=validation(model,job,val,scaler,cfg,args.device);scheduler.step(value)
        if value<best:
            best=value;bad=0;best_epoch=epoch
            torch.save(model.state_dict(),out/'best_model.pth')
        else:bad+=1
        row=dict(epoch=epoch,train_objective=total/seen,val_objective=value,seconds=time.perf_counter()-started,lr=opt.param_groups[0]['lr'])
        history.append(row);write(out/'history.json',history);print(json.dumps(row),flush=True)
        if cfg['es_patience'] and bad>=cfg['es_patience']:break
    selection=dict(best_epoch=best_epoch,val_objective=best,selection_split='validation',loss=cfg['loss'],checkpoint_sha256=digest(out/'best_model.pth'))
    write(out/'selection.json',selection)

def execute(job,seed,server,action):
    device = torch.device(server['device'])
    if device.type == 'cuda' and not torch.cuda.is_available():
        raise RuntimeError('CUDA is unavailable. Select an available device in the server configuration.')
    args,cfg,protocol,loaded=prepare(job,server);train,val,test,scaler=loaded
    seed_all(seed);out=Path(server['output_root'])/job['id']/f'seed_{seed}'
    fingerprint=dict(job=job,seed=seed,config=cfg,protocol=protocol,normalization=scaler.metadata(),data_sha256=digest(args.data_path),sources=source_hashes())
    stable=dict(fingerprint);stable['job']={k:v for k,v in job.items() if k not in ('enabled','seeds','scope','alias_of')}
    key=canonical(stable)
    if action=='train':
        if job['group']=='mask':raise ValueError('Mask experiments evaluate the parent checkpoint; never train them.')
        if out.exists():
            if (out/'selection.json').exists() and read(out/'config.json')['fingerprint']==key:
                print('Already trained:',out);return
            raise FileExistsError(f'{out}: partial or conflicting run. Archive this folder before rerunning; no silent overwrite.')
        out.mkdir(parents=True)
        config=dict(fingerprint=key,**fingerprint,split_boundaries=args.split_boundaries,time_origin=args.time_origin,
            python=sys.version,torch=torch.__version__,
            numpy=np.__version__,platform=platform.platform(),
            gpu=torch.cuda.get_device_name(device) if device.type == 'cuda' else None,
            timestamp_metadata=getattr(args,'timestamp_metadata',None),resolved_args={k:v for k,v in vars(args).items() if k!='timestamps'})
        write(out/'config.json',config)
        model=construct(job,args,cfg);fit(model,job,(train,val),scaler,args,cfg,out)
    else:
        freeze=Path(server['output_root'])/'evaluation_freeze.json'
        if not freeze.exists():raise RuntimeError('Run control.py freeze before opening the test set.')
        lock=read(freeze)
        if lock['sources']!=source_hashes() or lock['protocol']!=protocol or lock['experiments']!=read(ROOT/'configs/experiments.json'):
            raise RuntimeError('Code/protocol/experiment list differs from evaluation freeze.')
        trainjob=job
        if job['group']=='mask':trainjob=next(j for j in read(ROOT/'configs/experiments.json') if j['id']==job['parent'])
        parent=Path(server['output_root'])/trainjob['id']/f'seed_{seed}'
        saved=read(parent/'config.json')
        if saved['sources']!=source_hashes() or saved['data_sha256']!=fingerprint['data_sha256'] or saved['protocol']!=protocol:
            raise RuntimeError('Checkpoint provenance does not match the frozen code/data/protocol.')
        if saved.get('normalization') != scaler.metadata():
            raise RuntimeError('Training and evaluation scaling statistics differ.')
        if lock['checkpoints'].get(f'{trainjob["id"]}/seed_{seed}')!=digest(parent/'best_model.pth'):
            raise RuntimeError('Checkpoint was not locked at freeze time.')
        if (out/'test_metrics.json').exists():raise FileExistsError('Test already evaluated. No silent repeated test selection.')
        model=construct(trainjob,args,cfg);model.load_state_dict(torch.load(parent/'best_model.pth',map_location=args.device,weights_only=True))
        handle=mask_branch(model,('w/o LL','w/o LG','w/o HL','w/o HG').index(job['variant'])) if job['group']=='mask' else None
        out.mkdir(parents=True,exist_ok=True)
        if handle:write(out/'config.json',dict(fingerprint=key,**fingerprint,parent=str(parent),mask_position='pre-BRI zero',fixed_checkpoint=True))
        try:evaluate(model,job,test,scaler,args.device,out,protocol['save_predictions'])
        finally:
            if handle:handle.remove()

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('action',choices=['train','evaluate'])
    p.add_argument('--ids',required=True,help='Comma separated experiment IDs, or enabled')
    p.add_argument('--server',default='configs/server.json');p.add_argument('--seeds',help='Subset of configured seeds')
    p.add_argument('--execute',action='store_true');a=p.parse_args();server=read(a.server)
    jobs=read(ROOT/'configs/experiments.json')
    for j, seed in planned_runs(jobs, a.ids, a.seeds):
        if a.action=='train' and j['group']=='mask':continue
        print(f'{a.action}: {j["id"]} {j["dataset"]} {j["model"]} {j["variant"]} H={j["horizon"]} seed={seed}',flush=True)
        if a.execute:execute(j,seed,server,a.action)
    if not a.execute:print('DRY RUN ONLY. Add --execute after preflight.')
if __name__=='__main__':main()
