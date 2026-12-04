"""Sequential single-GPU stages; defaults to printing commands without execution."""
import argparse,json,subprocess,sys
from pathlib import Path
ROOT=Path(__file__).resolve().parent

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('stage',choices=['main','baseline','competitor','ablation','direction','evaluate','synthetic-train','synthetic-evaluate','diagnostics','efficiency'])
    p.add_argument('--server',default='configs/server.json');p.add_argument('--execute',action='store_true');a=p.parse_args()
    jobs=json.loads((ROOT/'configs/experiments.json').read_text(encoding='utf-8'));commands=[]
    if a.stage in ('main','baseline','competitor','ablation','direction','evaluate'):
        for j in jobs:
            if not j['enabled']:continue
            if a.stage!='evaluate' and j['group']!=a.stage:continue
            for seed in j['seeds']:
                commands.append([sys.executable,str(ROOT/'run.py'),'evaluate' if a.stage=='evaluate' else 'train','--ids',j['id'],'--seeds',str(seed),'--server',a.server])
    else:
        script,action={'synthetic-train':('synthetic.py','train'),'synthetic-evaluate':('synthetic.py','evaluate'),
                       'diagnostics':('diagnostics.py',None),'efficiency':('efficiency.py',None)}[a.stage]
        commands=[[sys.executable,str(ROOT/script)]+([action] if action else [])+['--server',a.server]]
    print(f'{len(commands)} commands; execute={a.execute}',flush=True)
    for command in commands:
        print(subprocess.list2cmdline(command),flush=True)
        if a.execute:subprocess.run(command+['--execute'],check=True,cwd=ROOT)
    if not a.execute:print('DRY RUN: no models trained or tested.')
if __name__=='__main__':main()
