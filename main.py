"""PolyCH · run the laboratory, inspect a pair of fields, or repeat the benchmarks."""
import argparse
import os
import subprocess
import sys
import webbrowser
from pathlib import Path

ROOT = Path(__file__).resolve().parent
for key in ('OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'OMP_NUM_THREADS'):
    os.environ[key] = '1'


def arguments():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('mode', nargs='?', default='demo', choices=[
        'demo','scan','inverse','benchmark','holdout','check','rebuild','fixed'])
    p.add_argument('--phi', type=float, default=.4)
    p.add_argument('--chi', type=float, default=4.)
    p.add_argument('--amplitude', type=float, default=.005)
    p.add_argument('--seed', type=int, default=42)
    p.add_argument('--n', type=int, default=128, choices=(32,64,128,256))
    p.add_argument('--steps', type=int, default=1200)
    p.add_argument('--every', type=int, default=20)
    p.add_argument('--out', type=Path, default=ROOT/'out')
    p.add_argument('--file', type=Path)
    p.add_argument('--a', type=int, default=4)
    p.add_argument('--b', type=int, default=5)
    p.add_argument('--open', action='store_true', help='open the offline viewer')
    return p.parse_args()


def main(args):
    if args.mode in ('rebuild','fixed'):
        # Existing research modules use local imports, so run them in their own process.
        subprocess.run([sys.executable, str(ROOT/'research'/'replay.py'),args.mode],
                       cwd=ROOT/'research',check=True)
        return
    if args.mode == 'check':
        subprocess.run([sys.executable,'-m','unittest','discover','-s','tests','-v'],
                       cwd=ROOT,check=True)
        return
    from experiment import export, simulate, sweep
    from estimate import benchmark, invert
    from viewer import render
    import numpy as np
    out = args.out.resolve()
    if args.mode in ('benchmark','holdout'):
        benchmark(out/args.mode,held_out=args.mode=='holdout')
    elif args.mode == 'inverse':
        source = args.file or out/'demo'/'fields.npz'
        if not source.is_file():
            raise ValueError('missing fields.npz, run python main.py demo first')
        with np.load(source,allow_pickle=False) as data:
            fields, times = data['fields'], data['t']
            if len(times)!=len(fields) or not 0 <= args.a < args.b < len(times):
                raise ValueError('require 0 <= a < b < frame count')
            est = invert(fields[args.a],fields[args.b],times[args.b]-times[args.a])
            print(f'Estimated chi_FH = {est:.8f}  (two-frame approximation)')
    elif args.mode == 'scan':
        summary = sweep(out/'scan')
        print('Completed',len(summary),'cases:',out/'scan'/'scan.csv')
    else:
        info, curve, fields = simulate(args.phi,args.chi,args.seed,args.n,
                                       args.steps,args.every,amplitude=args.amplitude)
        export(out/'demo',(info,curve,fields))
        path = out/'PolyCH.html'
        render(path,info,curve,fields)
        print(f"n={args.n} phi0={args.phi} chi={args.chi} seed={args.seed}")
        print(f"mass drift={info['drift']:.3g} max deltaF={info['rise']:.3g}")
        print('onset (sigma>=0.02):',info['onset'],'edge peak:',info['peak'])
        print('Viewer:',path)
        if args.open:
            webbrowser.open(path.as_uri())


if __name__ == '__main__':
    try:
        main(arguments())
    except ModuleNotFoundError as exc:
        sys.exit(f'Missing {exc.name} in {sys.executable}. Run python -m pip install -r requirements.txt')
    except (ValueError, ArithmeticError, FileNotFoundError, KeyError) as exc:
        sys.exit(f'Input or simulation error: {exc}')
