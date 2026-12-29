"""Recalculate publication comparisons without writing over the release data."""
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZipFile
import sys
import shutil
import subprocess

ROOT = Path(__file__).resolve().parent
FOLDERS = {'series11','fresh13','coarea13','implicit13','track13','weighted13','chem13'}


def prepare(work, solve):
    for src in ROOT.glob('*.py'):
        shutil.copyfile(src, work/src.name)
    for folder in FOLDERS | {'reference','results13','raw13','frames13','cache13'}:
        (work/folder).mkdir(exist_ok=True)
    for src in (ROOT/'reference').glob('*'):
        if src.is_file():
            shutil.copyfile(src,work/'reference'/src.name)
    with ZipFile(ROOT/'measurements.zip') as archive:
        for part in archive.namelist():
            item = Path(part)
            if len(item.parts)!=2 or item.parts[0] not in FOLDERS or item.suffix!='.csv':
                raise ValueError('Unexpected archive member: '+part)
            if solve and '_h' in item.name:
                continue
            (work/item).write_bytes(archive.read(part))
    if not solve:
        # A partial archive is meaningful only if all four files exist for a job.
        # Restrict reporting in this isolated copy. Never fill in a missing series.
        available = sorted(p.stem for p in (work/'implicit13').glob('*.csv'))
        if not available:
            raise ValueError('No complete fixed-step measurements')
        for tag in available:
            for name in ['implicit13','track13','chem13','coarea13']:
                if not (work/name/(tag+'.csv')).is_file():
                    raise ValueError('incomplete series: '+tag)
        (work/'available.txt').write_text('\n'.join(available),encoding='utf8')
        print('Measured fixed-step runs:',len(available),flush=True)


def replay(mode):
    if not __debug__:
        raise RuntimeError('run without -O so research assertions stay enabled')
    out = ROOT.parent/'out'
    out.mkdir(exist_ok=True)
    with TemporaryDirectory(dir=out) as d:
        work = Path(d)
        solve = mode=='fixed'
        prepare(work,solve)

        def run(module,*args):
            print('Running',module,*args,flush=True)
            subprocess.run([sys.executable,'-u',str(work/(module+'.py')),*args],
                           check=True,cwd=work)

        if solve:
            run('implicit13')
            run('track13','fixed')
            subprocess.run([sys.executable,'-c',
                'import interface13 as i; [i.one(x,True) for x in i.jobs13()]'],
                cwd=work,check=True)
        for name in ('topo11','network13','criterion13','inversion13'):
            run(name)
        run('interface13','summary')
        run('thermotopo13','summary')
        for name in ('evidence13','chem13','phasecheck13'):
            run(name)
        dest = out/('resimulated' if solve else 'rebuilt')
        shutil.copytree(work/'results13',dest,dirs_exist_ok=True)
        print('Results:',dest)


if __name__ == '__main__':
    replay(sys.argv[1] if len(sys.argv)>1 else 'rebuild')
