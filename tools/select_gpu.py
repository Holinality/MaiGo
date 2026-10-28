"""GPU selection needs only stdlib; works before torch is installed."""
import argparse,json,subprocess,sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'work'))
from hardware_policy import gpu_policy

def main():
    parser=argparse.ArgumentParser();parser.add_argument('--index',type=int,default=0);args=parser.parse_args()
    result=subprocess.run(['nvidia-smi','--query-gpu=name,compute_cap','--format=csv,noheader,nounits'],capture_output=True,text=True,timeout=10)
    if result.returncode:raise RuntimeError('无法读取 NVIDIA 显卡，请检查驱动；不会自动安装驱动')
    rows=result.stdout.strip().splitlines()
    if not 0<=args.index<len(rows):raise ValueError('显卡索引不存在')
    name,cap=rows[args.index].rsplit(',',1);major,minor=cap.strip().split('.')
    policy=gpu_policy(major,minor);policy.update(name=name.strip(),gpu_index=args.index)
    print(json.dumps(policy))

if __name__=='__main__':main()
