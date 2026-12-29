"""Fast 128² laboratory.  The paper-scale experiments live in research/."""
import csv
from pathlib import Path
import numpy as np
from research.phase import CH, Physics
from research.morphology import euler, first_minimum, s2

ROOT = Path(__file__).resolve().parent


def csv_write(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('w', newline='', encoding='utf-8-sig') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def csv_read(path):
    with path.open(encoding='utf-8-sig', newline='') as f:
        return list(csv.DictReader(f))


def shape(u, level):
    mask = u >= level
    edges = sum(np.count_nonzero(mask != np.roll(mask, 1, j)) for j in (0, 1))
    r, _, corr = s2(mask)
    return int(edges), euler(mask), first_minimum(r, corr)


def simulate(phi=.4, chi=4., seed=42, n=128, steps=1200, every=20, dt=2e-7, amplitude=.005):
    """Return snapshots before plotting. Fixed output times, possible internal subdivisions."""
    if not .2 <= phi <= .6 or not 1 <= chi <= 5 or not 0 < amplitude <= .03:
        raise ValueError('require 0.2 <= phi <= 0.6, 1 <= chi <= 5, 0 < amplitude <= 0.03')
    if steps < 1 or every < 1 or n % 2 or n < 8 or seed < 0:
        raise ValueError('positive step counts, non-negative seed and even grid >= 8 required')
    p = Physics(phi0=phi, chi=chi, amplitude=amplitude)
    model = CH(p, n=n, dt=dt, method='fast', seed=seed)
    frames, rows = [], []
    while True:
        u = model.u
        edges, ec, length = shape(u, phi+.01)
        frames.append(u.copy())
        rows.append(dict(step=model.steps, time=model.steps*dt, mean=u.mean(),
                         sigma=u.std(), F=model.energy(), edges=edges, euler=ec,
                         length=length, lo=u.min(), hi=u.max(), splits=model.subdivisions))
        if model.steps == steps:
            break
        model.advance(min(every, steps-model.steps))
    drift = max(abs(r['mean']-phi) for r in rows)
    rise = float(np.max(np.diff([r['F'] for r in rows])))
    if drift > 1e-9 or not np.isfinite(rise):
        raise ArithmeticError('mass balance failed or non-finite energy')
    # Endpoints cannot establish that a full peak has been observed.
    top = int(np.argmax([r['edges'] for r in rows]))
    peak = rows[top]['time'] if 0 < top < len(rows)-1 else None
    onset = next((r['time'] for r in rows if r['sigma'] >= .02), None)
    meta = dict(phi=phi, chi=chi, seed=seed, n=n, dt=dt, amplitude=amplitude,
                spin=p.spinodal, onset=onset, peak=peak, drift=drift, rise=rise)
    return meta, rows, np.stack(frames)


def export(folder, result):
    meta, rows, u = result
    csv_write(folder/'curve.csv', rows)
    csv_write(folder/'summary.csv', [meta])
    np.savez_compressed(folder/'fields.npz', fields=u, t=[r['time'] for r in rows],
                        **{k:v for k,v in meta.items() if v is not None})


def sweep(folder):
    summaries = []
    for phi in (.35, .45):
        for chi in (3.6, 4.2):
            for seed in (42, 43):
                out = simulate(phi, chi, seed)
                export(folder/f'phi{phi}_chi{chi}_s{seed}', out)
                summaries.append(out[0])
                print(phi, chi, seed, out[0]['onset'], flush=True)
    csv_write(folder/'scan.csv', summaries)
    return summaries
