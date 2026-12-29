"""§2.3, §3.1: 週期 Euler、二點自相關、結構因子、成長指數。"""
from functools import lru_cache
import numpy as np


def euler(mask):
    """週期方格的 Euler 示性數。前景四連通，對角接觸不視為相連。"""
    b = np.asarray(mask, dtype=bool)
    right = b & np.roll(b, -1, 1)
    down = b & np.roll(b, -1, 0)
    block = right & np.roll(right, -1, 0)
    # 以像素中心當頂點，相鄰者連邊，填滿的 2×2 方格為一面。
    return int(b.sum() - right.sum() - down.sum() + block.sum())


@lru_cache(maxsize=8)
def rings(n):
    k = np.fft.fftfreq(n)*n
    r = np.hypot(k[:, None], k[None, :])
    ids = np.rint(r).astype(int).ravel()
    return ids, np.bincount(ids), 2*np.pi*r


def s2(mask):
    """(17) 回傳 r、S2(r) 與 S2(r)/S2(0)。無前景時第三項為 NaN。"""
    n = len(mask)
    ids, count, _ = rings(n)
    power = abs(np.fft.rfft2(mask))**2
    ac = np.fft.irfft2(power, s=mask.shape)/mask.size
    vals = np.bincount(ids, weights=ac.ravel())[:n//2+1]/count[:n//2+1]
    norm = vals/vals[0] if vals[0] > 0 else vals*np.nan
    return np.arange(len(vals))/n, vals, norm


def first_minimum(r, z):
    """最先出現的內部極小值，局部二次插值到次網格解析度。"""
    hits = np.where((z[:-2] > z[1:-1]) & (z[1:-1] < z[2:]))[0]
    if not len(hits):
        return np.nan
    i = hits[0] + 1
    a, b, c = z[i-1:i+2]
    return r[i]+.5*(r[i+1]-r[i])*(a-c)/(a-2*b+c)


def fourier_length(u, phi0):
    """(18)–(19) 全頻譜求和，±q 權重相等，移除平均值的零模。"""
    q = rings(len(u))[2]
    power = abs(np.fft.fft2(u-phi0))**2
    power[0, 0] = 0
    den = (power*q).sum()
    return 2*np.pi*power.sum()/den if den > 0 else np.nan


def measure(m):
    u, p = m.u, m.p
    mask = u >= p.phi0+.01
    r, raw, norm = s2(mask)
    return dict(step=m.steps, t=m.steps*m.dt, mean=u.mean(), var=u.var(),
                minimum=u.min(), maximum=u.max(), energy=m.energy(),
                area=mask.mean(), euler=euler(mask),
                lambda_s2=first_minimum(r, norm), lambda_fft=fourier_length(u, p.phi0),
                subdivisions=m.subdivisions, iterations=m.iterations)


def exponent(t, y):
    valid = np.isfinite(y) & (y > 0) & (t > 0)
    if valid.sum() < 3:
        return np.nan
    return float(np.polyfit(np.log(t[valid]), np.log(y[valid]), 1)[0])


def summarize(rows):
    """峰值給 t_tr。保留三種長度，不把無法定義的長度替換成其他量。"""
    t = np.array([d['t'] for d in rows])
    e = np.array([d['euler'] for d in rows])
    i = int(e.argmax())
    peak = e[i]
    ok = bool(peak > 0 and 0 < i < len(e)-1)
    tr = t[i] if ok else np.nan
    ld = rows[i]['lambda_s2'] if ok else np.nan
    for d in rows:
        valid = ok and d['t'] >= tr and d['euler'] > 0
        d['lambda_euler'] = ld*np.sqrt(peak/d['euler']) if valid else np.nan
    result = dict(t_tr=tr, lambda_D=ld, peak_euler=int(peak), peak_interior=ok,
                  mass_drift=max(abs(d['mean']-rows[0]['mean']) for d in rows),
                  energy_rises=int(np.sum(np.diff([d['energy'] for d in rows]) > 1e-11)),
                  subdivisions=rows[-1]['subdivisions'], iterations=rows[-1]['iterations'])
    for method in ('euler', 's2', 'fft'):
        y = np.array([d['lambda_'+method] for d in rows])
        result['alpha_'+method] = exponent(t[t >= tr], y[t >= tr])
    return result


def complexity(a, b):
    """式 (20), (21) 的兩個自變數。"""
    if not (np.isfinite(a+b) and min(a, b) > 0):
        raise ValueError("no valid S2 minimum in snapshot pair")
    factor = np.exp((b-a)/a)
    return factor/((a+b)/2), factor
