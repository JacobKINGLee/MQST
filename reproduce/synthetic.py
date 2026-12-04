"""Known-factor simulation, pre-BRI perturbation/recovery diagnostics; never run by import."""
import bootstrap
from bootstrap import ROOT,np,torch
import argparse
from pathlib import Path
from types import SimpleNamespace
from runtime import *
from lib.add_window import WindowDataset
from lib.normalization import StandardScaler
from lib.dataloader import _make_time_features
from run import fit

SPEC=dict(length=4096,nodes=32,history=32,horizon=8,local_coverage=.25,noise_std=.05,
    rho=0.,perturbation_multiplier=1.25,seeds=list(range(2021,2026)),wave='db1',level=1,
    epochs=100,probe_ridge_alpha=1.,probe_stride=32,origin='relative_Monday_00:00')

def factors(seed,coverage=.25,rho=0.,length=4096,nodes=32):
    """LL/LG share low-band carriers; HL/HG high-band. rho couples same-band carriers."""
    rng=np.random.default_rng(seed);half=np.arange((length+1)//2)
    # Random phases and irrationally related periods avoid four identical carriers.
    waves=[np.sin(2*np.pi*half/p+rng.uniform(0,2*np.pi)) for p in (37,53,29,43)]
    waves=[w/np.sqrt(np.mean(w*w)) for w in waves]
    waves[1]=rho*waves[0]+np.sqrt(1-rho*rho)*waves[1]
    waves[3]=rho*waves[2]+np.sqrt(1-rho*rho)*waves[3]
    carriers=np.stack([np.repeat(w,2)[:length] for w in waves],-1)
    carriers[:,2:]*=((-1.)**np.arange(length))[:,None]
    masks=np.ones((4,nodes));count=max(1,round(nodes*coverage));masks[0]=0;masks[2]=0
    masks[0,:count]=1;masks[2,nodes//2:nodes//2+count]=1
    # Unit RMS per factor on training prefix, equalizes total factor energy before comparisons.
    f=carriers[:,:,None]*masks[None];cut=length-2*int(.2*length)
    f/=np.sqrt(np.mean(f[:cut]**2,axis=(0,2),keepdims=True)).clip(1e-8)
    return f.astype(np.float32)

def loaders(seed):
    f=factors(seed);rng=np.random.default_rng(seed+10000);raw=f.sum(1)+SPEC['noise_std']*rng.standard_normal((SPEC['length'],SPEC['nodes']))
    a=len(raw)-2*int(.2*len(raw));b=len(raw)-int(.2*len(raw));sc=StandardScaler(raw[:a].mean(),raw[:a].std())
    data=np.concatenate([sc.transform(raw.astype(np.float32))[...,None],_make_time_features(len(raw),SPEC['nodes'],24)],-1)
    ds=[WindowDataset(data[s:e],32,8,s) for s,e in ((0,a),(a,b),(b,len(raw)))]
    return f,data,sc,[torch.utils.data.DataLoader(d,batch_size=8,shuffle=i==0) for i,d in enumerate(ds)],(a,b)

def configuration(device):
    cfg=dict(read(ROOT/'configs/protocol.json')['mqst']);cfg.update(epochs=SPEC['epochs'],batch_size=8,effective_batch_size=64)
    args=SimpleNamespace(**cfg,lag=32,horizon=8,num_nodes=32,K=8,wave='db1',steps_per_day=24,device=device)
    job=dict(id='S_TRAIN',model='MQST-Net',variant='Full',history=32,horizon=8,reported_scale='original')
    return args,cfg,job

@torch.no_grad()
def details(model,values,origins,scaler,device):
    result=[];pred=[];post=[]
    def hook(module,inputs,output):post.append(output[0].detach().cpu().numpy()[0])
    handle=model.bri.register_forward_hook(hook)
    for start in origins:
        raw=values[start:start+32]
        x=np.empty((1,32,32,3),np.float32);x[0,...,0]=scaler.transform(raw)
        stamps=_make_time_features(SPEC['length'],32,24)[start:start+32];x[0,...,1:]=stamps
        x=torch.from_numpy(x).to(device)
        p,d=model(x[...,:1].permute(0,3,2,1),x,return_details=True)
        result.append(d['branch_features'].cpu().numpy()[0]);pred.append(p.cpu().numpy()[0,...,0]*scaler.std+scaler.mean)
    handle.remove()
    return np.asarray(result),np.asarray(pred),np.asarray(post)

def scenario_list():
    cases=[]
    for i in range(4):cases.append(dict(id=f'S{i+1:03}',kind='single',factor=i,noise=.05,coverage=.25,rho=0.))
    for i in range(4):cases.append(dict(id=f'S{i+5:03}',kind='mixed_intervention',factor=i,noise=.05,coverage=.25,rho=0.))
    for i,noise in enumerate([0.,.1,.3],9):cases.append(dict(id=f'S{i:03}',kind='noise',noise=noise,coverage=.25,rho=0.))
    for i,c in enumerate([.125,.25,.5],12):cases.append(dict(id=f'S{i:03}',kind='coverage',noise=.05,coverage=c,rho=0.))
    for i,rho in enumerate([0.,.5,.9],15):cases.append(dict(id=f'S{i:03}',kind='correlation',noise=.05,coverage=.25,rho=rho))
    return cases

def train(seed,server):
    out=Path(server['output_root'])/'synthetic'/f'seed_{seed}'
    if out.exists():raise FileExistsError('Synthetic run exists; never overwrite')
    seed_all(seed);args,cfg,job=configuration(server['device']);f,data,sc,loads,bounds=loaders(seed)
    model=construct(job,args,cfg);out.mkdir(parents=True)
    write(out/'config.json',dict(spec=SPEC,seed=seed,source=source_hashes(),config=cfg,normalization=dict(mean=float(sc.mean),std=float(sc.std))))
    np.savez_compressed(out/'known_factors.npz',factors=f)
    fit(model,job,(loads[0],loads[1]),sc,args,cfg,out)

def evaluate_synthetic(seed,server):
    out=Path(server['output_root'])/'synthetic'/f'seed_{seed}';saved=read(out/'config.json')
    if saved['spec']!=SPEC or saved['source']!=source_hashes():raise ValueError('Synthetic configuration/source mismatch')
    if (out/'results.json').exists():raise FileExistsError('Synthetic test already evaluated')
    selection=read(out/'selection.json')
    if digest(out/'best_model.pth')!=selection['checkpoint_sha256']:raise ValueError('Changed synthetic checkpoint')
    seed_all(seed);args,cfg,job=configuration(server['device']);f,data,sc,loads,(a,b)=loaders(seed)
    model=construct(job,args,cfg);model.load_state_dict(torch.load(out/'best_model.pth',map_location=args.device,weights_only=True));model.eval()
    origins=np.arange(b,SPEC['length']-32-8+1,32);rows=[]
    # Ridge probes are fit on training prefix only; four outputs (known factors) per branch.
    train_origins=np.arange(0,a-32-8+1,SPEC['probe_stride']);raw=data[...,0]*sc.std+sc.mean
    z,_,post=details(model,raw,train_origins,sc,args.device);xt=z[:,-1].reshape(-1,4,args.channels)
    truth=f[train_origins+31].transpose(0,2,1).reshape(-1,4)
    probes=[]
    for branch in range(4):
        xx=np.column_stack([xt[:,branch],np.ones(len(xt))]);penalty=np.eye(xx.shape[1]);penalty[-1,-1]=0
        probes.append(np.linalg.solve(xx.T@xx+SPEC['probe_ridge_alpha']*penalty,xx.T@truth))
    px=np.column_stack([post[:,-1].reshape(-1,args.channels),np.ones(len(truth))])
    postprobe=np.linalg.solve(px.T@px+SPEC['probe_ridge_alpha']*penalty,px.T@truth)
    for case in scenario_list():
        fcase=factors(seed,case['coverage'],case['rho']);noise=np.random.default_rng(seed+10000).standard_normal((4096,32))*case['noise']
        rawcase=fcase.sum(1)+noise
        if case['kind']=='single':rawcase=fcase[:,case['factor']]+noise
        z,p,post=details(model,rawcase,origins,sc,args.device)
        target=np.stack([rawcase[t+32:t+40] for t in origins]);error=p-target
        response=np.zeros((4,4));perturbed_mae=[];perturbed_mse=[]
        for factor in range(4):
            altered=rawcase+(SPEC['perturbation_multiplier']-1)*fcase[:,factor]
            za,pa,_=details(model,altered,origins,sc,args.device)
            response[factor]=np.sqrt(np.mean((za-z)**2,axis=(0,1,2,4)))/(np.sqrt(np.mean(z*z,axis=(0,1,2,4)))+1e-8)
            altered_target=np.stack([altered[t+32:t+40] for t in origins]);perturbed_mae.append(float(np.mean(np.abs(pa-altered_target))))
            perturbed_mse.append(float(np.mean((pa-altered_target)**2)))
        desired=fcase[origins+31].transpose(0,2,1).reshape(-1,4);r2=[]
        for branch in range(4):
            xx=np.column_stack([z[:,-1,:,branch,:].reshape(-1,args.channels),np.ones(len(desired))]);recovered=xx@probes[branch]
            denom=((desired-desired.mean(0))**2).sum(0);r2.append((1-((desired-recovered)**2).sum(0)/np.maximum(denom,1e-12)).tolist())
        px=np.column_stack([post[:,-1].reshape(-1,args.channels),np.ones(len(desired))])
        postr2=1-((desired-px@postprobe)**2).sum(0)/np.maximum(((desired-desired.mean(0))**2).sum(0),1e-12)
        rows.append(dict(**case,seed=seed,
            mae=perturbed_mae[case['factor']] if case['kind']=='mixed_intervention' else float(np.abs(error).mean()),
            mse=perturbed_mse[case['factor']] if case['kind']=='mixed_intervention' else float((error**2).mean()),
            unperturbed_mae=float(np.abs(error).mean()),post_BRI_recovery_r2_by_factor=postr2.tolist(),
            response_matrix_factor_by_branch=response.tolist(),ridge_recovery_r2_branch_by_factor=r2,
            diagonal_response_share=float(np.trace(response)/max(response.sum(),1e-12)),perturbed_mae_by_factor=perturbed_mae,
            evaluation_origins=origins.tolist(),model='same mixed-trained Full checkpoint for every scenario'))
    write(out/'results.json',dict(rows=rows,branch_order=['LL','LG','HL','HG'],
        limitation='Designed db1-aligned synthetic factors and fixed linear probes; selectivity/recoverability evidence, not independence, causality, or unique identifiability.'))

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('action',choices=['prepare','train','evaluate']);p.add_argument('--server',default='configs/server.json')
    p.add_argument('--seeds',default='2021,2022,2023,2024,2025');p.add_argument('--execute',action='store_true');a=p.parse_args()
    if a.action=='prepare':
        write(ROOT/'configs/synthetic.json',dict(spec=SPEC,scenarios=scenario_list()))
        lines=['# 合成实验结果空表','','同一个混合因素模型，在 17 种预定义条件下评估；种子 2021–2025。','',
            '| ID | seed | 条件 | MAE | MSE | 对角响应占比 | 4×4响应矩阵路径 | 4×4恢复R²路径 |','|---|---|---|---|---|---|---|---|']
        for c in scenario_list():
            for seed in SPEC['seeds']:lines.append(f'| {c["id"]} | {seed} | {c["kind"]} | | | | | |')
        (ROOT/'results_blank').mkdir(exist_ok=True);(ROOT/'results_blank/合成实验结果空表.md').write_text('\n'.join(lines)+'\n',encoding='utf-8');return
    server=read(a.server)
    for seed in map(int,a.seeds.split(',')):
        if seed not in SPEC['seeds']:raise ValueError('Seed outside protocol')
        print(a.action,'synthetic',seed)
        if a.execute:
            if not torch.cuda.is_available() or not server['device'].startswith('cuda'):raise RuntimeError('Formal synthetic runs require CUDA server')
            torch.set_num_threads(server.get('num_threads',4))
            (train if a.action=='train' else evaluate_synthetic)(seed,server)
if __name__=='__main__':main()
