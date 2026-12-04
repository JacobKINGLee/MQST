"""Controlled ablations. Full calls the unmodified archived MQSTNet."""
import bootstrap
from bootstrap import torch
from torch import nn
from model import MQSTNet
from modules import sparsemax
import importlib

class RawStreams(nn.Module):
    def __init__(self, original):
        super().__init__(); self.low=original.trend_projection; self.high=original.event_projection
    def forward(self, x):
        return self.low(x).relu(), self.high(x).relu()

class ValueOnlyTrend(nn.Module):
    def __init__(self, original):
        super().__init__()
    def forward(self, x, time_features): return x

class NoGraph(nn.Module):
    def forward(self, x, graph): return x

class Fusion(nn.Module):
    def __init__(self, width, mode):
        super().__init__(); self.mode=mode
        if mode=='Concat-MLP': self.net=nn.Sequential(nn.Linear(4*width,width),nn.ReLU(),nn.Linear(width,width))
        if mode=='Gated Fusion': self.gate=nn.Linear(width,1)
    def forward(self, paths):
        if self.mode=='Sum Fusion': out=paths.sum(-2)
        elif self.mode=='Concat-MLP': out=self.net(paths.flatten(-2))
        else: out=(paths*self.gate(paths).softmax(-2)).sum(-2)
        return out, paths.new_zeros(*paths.shape[:-2],4,4)

class RingNeighbors(nn.Module):
    """No-DEKND control: deterministic node-index ring, fixed K, no learned scoring."""
    def __init__(self, k): super().__init__(); self.k=k
    def forward(self,x):
        b,_,n,_=x.shape;k=min(self.k,n)
        offsets=torch.arange(k,device=x.device)-k//2
        ids=(torch.arange(n,device=x.device)[:,None]+offsets)%n
        ids=ids[None].expand(b,-1,-1)
        return ids,torch.ones_like(ids,dtype=torch.bool),x.new_zeros(b,n,n),x.new_zeros(b,n,n)

class IndependentGraphs(nn.Module):
    """Separate local/global softmax per head, then average heads; same projections."""
    def __init__(self, original): super().__init__();self.original=original
    def forward(self,x,ids,mask):
        o=self.original;b,t,n,_=x.shape
        features=o.norm(o.input_projection(x));q=o._heads(o.query(features))
        kg=o._heads(o.global_key(features));kl=o._heads(o.local_key(features))
        by_node=kl.permute(0,3,1,2,4);batch=torch.arange(b,device=x.device)[:,None,None]
        gathered=by_node[batch,ids].permute(0,3,4,1,2,5)
        sg=q@kg.transpose(-2,-1)/o.head_width**.5
        sl=(q.unsqueeze(-2)*gathered).sum(-1)/o.head_width**.5
        sl=sl+(mask.to(sl.dtype)+o.epsilon).log()[:,None,None]
        g=sg.softmax(-1).mean(2);lw=sl.softmax(-1).mean(2)
        local=x.new_zeros(b,t,n,n).scatter_add(-1,ids[:,None].expand(-1,t,-1,-1),lw)
        return g,local,torch.cat([g,lw],-1)

class DirectionNeighbors(nn.Module):
    def __init__(self, original, directed): super().__init__();self.original=original;self.directed=directed
    def forward(self,x):
        _,_,d,_=self.original(x);s=d if self.directed else (d+d.transpose(-2,-1))/2
        ids=s.topk(min(self.original.capacity,x.shape[2]),dim=-1).indices
        return ids,torch.ones_like(ids,dtype=torch.bool),d,sparsemax(s)

def make_mqst(args, variant='Full'):
    m=MQSTNet(args)
    if variant=='Full': return m
    if variant=='w/o TFD': m.tfd=RawStreams(m.tfd)
    elif variant=='w/o DEKND': m.deknd=RingNeighbors(args.K)
    elif variant=='w/o LGCDGC': m.csd=IndependentGraphs(m.csd)
    elif variant=='w/o DGCN': m.diffusion=NoGraph()
    elif variant=='w/o SConv': m.event_encoder=nn.Identity()
    elif variant=='w/o Trend-MLP': m.trend_encoder=ValueOnlyTrend(m.trend_encoder)
    elif variant in ('Sum Fusion','Concat-MLP','Gated Fusion'): m.bri=Fusion(args.channels,variant)
    elif variant in ('Directed Top-K','Symmetric Top-K'): m.deknd=DirectionNeighbors(m.deknd,variant.startswith('Directed'))
    else: raise ValueError(variant)
    return m

def mask_branch(model, index):
    """Zero one encoded branch immediately before BRI; keep all weights fixed."""
    def hook(module, inputs):
        paths=inputs[0].clone();paths[...,index,:]=0
        return (paths,)
    return model.bri.register_forward_pre_hook(hook)

class Baseline(nn.Module):
    def __init__(self,args,configuration,model_name):
        super().__init__()
        from types import SimpleNamespace
        module_path = bootstrap.ROOT / 'vendor/Time-Series-Library/models' / f'{model_name}.py'
        if not module_path.is_file():
            raise FileNotFoundError(f'{module_path} is missing. Run fetch_baselines.py first.')
        cfg=dict(configuration,task_name='long_term_forecast',seq_len=args.lag,pred_len=args.horizon,
                 enc_in=args.num_nodes,dec_in=args.num_nodes,c_out=args.num_nodes,embed='timeF',freq='h')
        self.cfg=SimpleNamespace(**cfg)
        self.net=importlib.import_module('models.'+model_name).Model(self.cfg)
    @staticmethod
    def marks(stamps):
        # The same day/week information supplied to MQST; no target values.
        day=stamps[:,:,0,1];week=stamps[:,:,0,2]/7
        return torch.stack([torch.sin(2*torch.pi*day),torch.cos(2*torch.pi*day),
                            torch.sin(2*torch.pi*week),torch.cos(2*torch.pi*week)],-1)
    def forward(self,x,y_calendar):
        enc=x[...,0];label=self.cfg.label_len
        dec=torch.cat([enc[:,-label:],enc.new_zeros(len(x),self.cfg.pred_len,enc.shape[-1])],1)
        mark_enc=self.marks(x);mark_dec=torch.cat([mark_enc[:,-label:],self.marks(y_calendar)],1)
        output=self.net(enc,mark_enc,dec,mark_dec)
        if isinstance(output,tuple):output=output[0]
        return output.unsqueeze(-1)

class STIDGCNAdapter(nn.Module):
    """Pinned author model; ocean changes only the final number of forecast outputs."""
    def __init__(self,args,configuration):
        super().__init__()
        module_path = bootstrap.ROOT / 'vendor/STIDGCN/model.py'
        if not module_path.is_file():
            raise FileNotFoundError(f'{module_path} is missing. Run fetch_baselines.py first.')
        spec=importlib.util.spec_from_file_location('author_stidgcn', module_path)
        module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
        if args.lag!=12:raise ValueError('Author STIDGCN tree/readout expects history 12')
        self.net=module.STIDGCN(args.device,3,args.num_nodes,configuration['channels'],args.steps_per_day,configuration['dropout'])
        if args.horizon!=12:
            self.net.regression_layer=nn.Conv2d(configuration['channels']*2,args.horizon,kernel_size=(1,12))
    def forward(self,x,y_calendar):return self.net(x.permute(0,3,2,1))
