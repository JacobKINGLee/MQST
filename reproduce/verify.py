"""Regression checks on tiny generated arrays/toy linear model, never fit MQST or a baseline."""
import bootstrap
from bootstrap import ROOT,np,torch
import tempfile
from pathlib import Path
from types import SimpleNamespace
from runtime import *
from lib.add_window import WindowDataset
from lib.normalization import StandardScaler
from lib.dataloader import _make_time_features
from run import fit
from analyze import hac_test,block_ci,collect
from synthetic import factors,details,configuration,scenario_list

def main():
    torch.set_num_threads(2);seed_all(2021);checks=[]
    raw=np.arange(120*3,dtype=np.float32).reshape(120,3,1)/100;scaler=StandardScaler(raw[:72].mean(),raw[:72].std())
    data=np.concatenate([scaler.transform(raw),_make_time_features(120,3,24)],-1)
    sets=[WindowDataset(data[s:e],4,2,s) for s,e in [(0,72),(72,96),(96,120)]]
    assert [len(d) for d in sets]==[67,19,19]
    assert np.isclose(sets[0].data[...,0].mean(),0,atol=1e-6)
    assert sets[2].start_offset+len(sets[2])-1+4+2==120
    checks.append('training-only scaler and noncrossing split/window origin arithmetic')
    class Toy(torch.nn.Module):
        def __init__(self):super().__init__();self.slope=torch.nn.Parameter(torch.tensor(.5))
        def forward(self,x,calendar):return (self.slope*x[:,-1:,:,:1]).expand(-1,2,-1,-1)
    cfg=dict(learning_rate=.01,weight_decay=0.,batch_size=3,effective_batch_size=6,epochs=1,es_patience=0,loss='mse_standardized')
    job=dict(model='Toy',history=4,horizon=2,reported_scale='original')
    loads=[torch.utils.data.DataLoader(ds,batch_size=3,shuffle=False) for ds in sets]
    with tempfile.TemporaryDirectory(prefix='mqst_regression_') as tmp:
        out=Path(tmp);toy=Toy();fit(toy,job,(loads[0],loads[1]),scaler,SimpleNamespace(device='cpu'),cfg,out)
        selected=read(out/'selection.json');assert selected['selection_split']=='validation'
        assert selected['checkpoint_sha256']==digest(out/'best_model.pth')
        result=evaluate(toy,job,loads[2],scaler,'cpu',out,True)
        pred=np.load(out/'pred_standardized.npy');target=np.stack([d[1][...,:1].numpy() for d in sets[2]])
        expected=np.mean(np.abs(pred.astype(np.float64)-target.astype(np.float64)))
        assert np.isclose(result['standardized']['overall']['mae'],expected)
        with np.load(out/'origin_losses.npz') as losses:assert np.array_equal(losses['origin'],np.arange(100,119))
        # Gradient accumulation weighted by actual sample counts, including a final partial group.
        torch.manual_seed(12);a=torch.nn.Linear(2,1,bias=False);b=torch.nn.Linear(2,1,bias=False);b.load_state_dict(a.state_dict())
        x=torch.randn(5,2);y=torch.randn(5,1);((a(x)-y)**2).mean().backward()
        for s,e in [(0,2),(2,4),(4,5)]:(((b(x[s:e])-y[s:e])**2).mean()*(e-s)).backward()
        for p in b.parameters():p.grad/=5
        assert torch.allclose(a.weight.grad,b.weight.grad,atol=1e-6)
    checks+=['toy-only train/checkpoint validation selection','streaming metrics equal full-array calculation','origin loss export and memmap','sample-weighted accumulation including partial batch']
    f=factors(2021);assert f.shape==(4096,4,32)
    assert np.allclose(f[::2,:2],f[1::2,:2]);assert np.allclose(f[::2,2:],-f[1::2,2:])
    assert np.allclose(np.mean(f[:2458]**2,axis=(0,2)),1,atol=.002)
    args,config,job=configuration('cpu');model=construct(job,args,config);model.eval()
    z,p,post=details(model,f.sum(1),[0,32],StandardScaler(0,1),'cpu')
    assert z.shape==(2,32,32,4,32) and p.shape==(2,8,32) and post.shape==(2,32,32,32)
    assert len(scenario_list())==17
    checks+=['known synthetic low/high bands and equal train RMS','pre/post-BRI synthetic hooks and shapes']
    d=np.random.default_rng(2021).normal(size=300);result=hac_test(d,12);ci=block_ci(d,12,reps=100)
    assert result['hac_lag']>=11 and 0<=result['p']<=1 and ci['ci_low']<ci['ci_high']
    assert hac_test(np.zeros(20),4)['p'] is None
    checks.append('HAC lag, paired block bootstrap, constant-difference undefined test handling')
    jobs=read(ROOT/'configs/experiments.json');assert len(jobs)==321 and len(set(j['id'] for j in jobs))==321
    assert len([j for j in jobs if j['group']=='main'])==38
    assert all(j['reported_scale']==('standardized' if j['history']==96 else 'original') for j in jobs)
    checks.append('321 unique experiment IDs; 38 Full settings; explicit metric scales')
    write(ROOT/'validation/pipeline_regression.json',dict(status='PASS',checks=checks,formal_training=False,
        note='Only a 1-parameter toy model had optimizer updates; MQST/baselines received no fitted experimental checkpoints.'))
    print('All pipeline checks passed.')
if __name__=='__main__':main()
