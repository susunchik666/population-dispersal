"""Run from any working directory. Fail on the first unsuccessful stage."""
import os
from pathlib import Path
import subprocess
import sys

if __name__=='__main__':
    os.chdir(Path(__file__).resolve().parent)
    os.environ.update(OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',MPLBACKEND='Agg')
    for script in ['task1','task2','extension','task3','task4','task5','modal_checks','validate','figures','print_figures','talk_figures']:
        print('Running',script,flush=True)
        subprocess.run([sys.executable,'-u',script+'.py'],check=True)
