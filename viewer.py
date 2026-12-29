"""Self-contained browser report. No CDN, notebook kernel or local server."""
import base64
import json
import numpy as np
from experiment import ROOT, csv_read
from estimate import invert


def historical():
    folder = ROOT/'research'/'results13'
    source = csv_read(folder/'coarea_conditions.csv')
    rows = {}
    for d in source:
        if d['method'] in ('P','H','Q','edgeRate','peak','voteEdge'):
            entry = rows.setdefault(d['key'],dict(ref=float(d['ref']),rho=float(d['atPaper'])))
            entry[d['method']] = float(d['T'])
    for d in csv_read(folder/'conditions.csv'):
        if d['batch']=='new' and d['method']=='chi':
            rows[d['key']]['chi'] = float(d['T'])
    return rows


def render(path, meta, rows, fields):
    for r in rows:
        # JSON has no NaN. Missing correlation minima are shown as a dash.
        if not np.isfinite(r['length']):
            r['length'] = None
    pixel = [base64.b64encode(np.rint(u*255).astype('uint8').tobytes()).decode('ascii')
             for u in fields]
    est = [None]
    for i,(a,b) in enumerate(zip(fields,fields[1:])):
        try:
            est.append(invert(a,b,rows[i+1]['time']-rows[i]['time']))
        except ValueError:
            est.append(None)
    data = dict(meta=meta, curve=rows, pixel=pixel, pairs=est, refs=historical(),
                mae=csv_read(ROOT/'examples'/'mae.csv'))
    text = (ROOT/'viewer.html.in').read_text(encoding='utf-8')
    dest = text.replace('/*PAYLOAD*/',json.dumps(data,allow_nan=False,separators=(',',':')))
    path.write_text(dest,encoding='utf-8')
