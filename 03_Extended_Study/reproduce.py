"""Start a new run without writing into the archived result directories."""
from pathlib import Path
import argparse, shutil, sys, subprocess
from datetime import datetime
import os

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--workers',default=4,type=int)
    parser.add_argument('--output',type=Path)
    args=parser.parse_args()
    if args.workers<1:
        parser.error('Choose at least one worker.')
    here=Path(__file__).resolve().parent
    dst=args.output or here/('repeat_'+datetime.now().strftime('%Y%m%d_%H%M%S'))
    dst=dst.resolve()
    dst.mkdir(parents=True,exist_ok=False)
    for pattern in ['*.py','pyproject.toml','uv.lock','protocol.md','README.md']:
        for f in here.glob(pattern):
            shutil.copyfile(f,dst/f.name)
    (dst/'results').mkdir()
    shutil.copyfile(here/'results'/'original_adult_baselines.csv',dst/'results'/'original_adult_baselines.csv')
    print('Fresh study directory:',dst,flush=True)
    def run(*cmd):
        print('Running',' '.join(cmd),flush=True)
        subprocess.run([sys.executable,'-u',*cmd],cwd=dst,check=True)
    run('prepare.py')
    run('-m','pytest','test_study.py')
    run('generate.py','--smoke')
    run('generate.py','--workers',str(args.workers))
    run('evaluate.py','--workers',str(args.workers))
    for file in ['analyse','verify','diagnostics','review','figures','supplement']:
        run(file+'.py')
    print('Finished. Review all new results before revising manuscript text.')
if __name__=='__main__':
    main()
