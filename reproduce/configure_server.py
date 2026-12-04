"""Write machine-local paths; does not import torch or start any experiment."""
import argparse,json
from pathlib import Path
ROOT=Path(__file__).resolve().parent
def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--data-root',default='data');p.add_argument('--output-root',default='results');p.add_argument('--device',default='cuda:0');p.add_argument('--force',action='store_true');a=p.parse_args()
    target=ROOT/'configs/server.json'
    if target.exists() and not a.force:raise FileExistsError('server.json exists; use --force only to update paths deliberately')
    config=dict(data_root=str(Path(a.data_root).resolve()),output_root=str(Path(a.output_root).resolve()),device=a.device,num_threads=4)
    target.write_text(json.dumps(config,indent=2)+'\n',encoding='utf-8');print(target)
if __name__=='__main__':main()
