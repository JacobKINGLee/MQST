"""Quantitative attention diagnostics on frozen Full checkpoints, no refitting."""
import bootstrap
from bootstrap import ROOT,np,torch
import argparse
from pathlib import Path
from runtime import *

@torch.no_grad()
def diagnose(job,seed,server,index):
    args,cfg,protocol,loaded=prepare(job,server);seed_all(seed)
    folder=Path(server['output_root'])/job['id']/f'seed_{seed}'
    lock=read(Path(server['output_root'])/'evaluation_freeze.json')
    if lock['sources']!=source_hashes() or lock['checkpoints'][f'{job["id"]}/seed_{seed}']!=digest(folder/'best_model.pth'):
        raise ValueError('Checkpoint/source freeze mismatch')
    model=construct(job,args,cfg);model.load_state_dict(torch.load(folder/'best_model.pth',map_location=args.device,weights_only=True));model.eval()
    # Predeclared evenly spaced 64 test windows, fixed independently of prediction errors.
    data=loaded[2].dataset;ids=np.unique(np.linspace(0,len(data)-1,min(64,len(data)),dtype=int));rows=[]
    branch_matrix=np.zeros((4,4),dtype=np.float64)
    for i in ids:
        x,y=data[int(i)];x=x[None].to(args.device)
        pred,details=model(x[...,:1].permute(0,3,2,1),x,return_details=True)
        att=details['branch_attention'];branch_matrix+=att.mean((0,1,2)).cpu().numpy()
        entropy=-(att.clamp_min(1e-12)*att.clamp_min(1e-12).log()).sum(-1).mean()/np.log(4)
        rows.append(dict(origin=int(data.start_offset+i+job['history']),normalized_BRI_entropy=float(entropy),
            global_probability_mass=float(details['global'].sum(-1).mean()),local_probability_mass=float(details['local'].sum(-1).mean())))
    result=dict(id=f'I{index:03}',source=job['id'],seed=seed,sampling='64 evenly spaced test windows or all if fewer',
        branch_order=['LL','LG','HL','HG'],mean_attention_matrix=(branch_matrix/len(ids)).tolist(),rows=rows,
        normalized_BRI_entropy=float(np.mean([r['normalized_BRI_entropy'] for r in rows])),
        global_probability_mass=float(np.mean([r['global_probability_mass'] for r in rows])),
        local_probability_mass=float(np.mean([r['local_probability_mass'] for r in rows])),
        interpretation='attention routing diagnostics, not causal importance or unique factor identification')
    write(Path(server['output_root'])/'diagnostics'/f'I{index:03}_seed{seed}.json',result)

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--server',default='configs/server.json');p.add_argument('--execute',action='store_true');a=p.parse_args()
    server=read(a.server);jobs=[j for j in read(ROOT/'configs/experiments.json') if j['group']=='main' and (j['dataset'].startswith('PEMS') or j['dataset'] in ('wave_NanHai','electricity'))]
    for index,j in enumerate(jobs,1):
        for seed in range(2021,2026):
            print(f'I{index:03} <- {j["id"]} seed={seed}')
            if a.execute:diagnose(j,seed,server,index)
if __name__=='__main__':main()
