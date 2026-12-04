"""CUDA-only timing/memory protocol. Fresh models; no scientific accuracy results."""
import bootstrap
from bootstrap import ROOT,np,torch
import argparse,time,gc
from pathlib import Path
from runtime import *

def measure(job,server,nodes=None):
    args,cfg,protocol,loaded=prepare(job,server);seed_all(2021)
    x,y=next(iter(loaded[0]));del loaded
    if nodes:
        # Nested deterministic subsets of the same PeMS07 nodes; no data-driven selection.
        indices=np.sort(np.random.default_rng(2021).permutation(args.num_nodes)[:nodes]);args.num_nodes=nodes;x=x[:,:,indices];y=y[:,:,indices]
    else:indices=np.arange(args.num_nodes)
    x=x.to(args.device);y=y.to(args.device);results=[]
    for mode in ('inference','train_step'):
        model=construct(job,args,cfg);opt=torch.optim.Adam(model.parameters(),lr=cfg['learning_rate'])
        model.train(mode=='train_step')
        def step():
            if mode=='train_step':
                opt.zero_grad(set_to_none=True);out=predict(model,job,x,y);(out-y[...,:1]).abs().mean().backward();opt.step()
            else:
                with torch.no_grad():out=predict(model,job,x,y)
        for _ in range(10):step()
        torch.cuda.synchronize()
        for repeat in range(1,6):
            torch.cuda.reset_peak_memory_stats();started=time.perf_counter()
            for _ in range(20):step()
            torch.cuda.synchronize();elapsed=(time.perf_counter()-started)*1000/20
            results.append(dict(mode=mode,repeat=repeat,milliseconds_per_batch=elapsed,milliseconds_per_sample=elapsed/len(x),
                peak_allocated_mib=torch.cuda.max_memory_allocated()/2**20,peak_reserved_mib=torch.cuda.max_memory_reserved()/2**20))
        parameters=sum(p.numel() for p in model.parameters())
        if mode=='train_step':
            gradient_parameters=sum(p.numel() for p in model.parameters() if p.grad is not None)
            no_gradient_names=[name for name,p in model.named_parameters() if p.grad is None]
        del model,opt;gc.collect();torch.cuda.empty_cache()
    return dict(dataset=job['dataset'],nodes=args.num_nodes,node_indices=indices.tolist(),history=args.lag,horizon=args.horizon,
        batch_size=len(x),precision='float32',TF32=False,parameters=parameters,parameters_with_loss_gradient=gradient_parameters,
        parameters_without_loss_gradient=no_gradient_names,gpu=torch.cuda.get_device_name(args.device),
        torch=torch.__version__,warmup=10,iterations_per_repeat=20,repetitions=5,rows=results,
        scope='model-only device-resident timing; training step includes backward and Adam; no data loader or CPU/GPU transfers',
        complexity='dense global graph scales quadratically in N; timing does not demonstrate subquadratic complexity')

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--server',default='configs/server.json');p.add_argument('--execute',action='store_true');a=p.parse_args()
    server=read(a.server);jobs=read(ROOT/'configs/experiments.json')
    configs=[('M004',None),('M002',None),('M035',None),('M003',None)]+[('M003',n) for n in [100,300,600,883]]
    for i,(ident,n) in enumerate(configs,1):
        print(f'E{i:03}: {ident}, nodes={n or "all"}')
        if not a.execute:continue
        if not torch.cuda.is_available():raise RuntimeError('CUDA required; CPU timing is not a 3090 result')
        job=next(j for j in jobs if j['id']==ident)
        try:result=dict(id=f'E{i:03}',status='PASS',**measure(job,server,n))
        except torch.OutOfMemoryError:
            result=dict(id=f'E{i:03}',status='OOM',dataset=job['dataset'],nodes=n or read(ROOT/'configs/datasets.json')[job['dataset']]['nodes'])
            gc.collect();torch.cuda.empty_cache()
        write(Path(server['output_root'])/'efficiency'/f'E{i:03}.json',result)
if __name__=='__main__':main()
