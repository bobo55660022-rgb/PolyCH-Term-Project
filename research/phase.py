"""§2.1  Flory–Huggins / Cahn–Hilliard, unit periodic square, array order [y,x]."""
from dataclasses import dataclass, asdict
import numpy as np

# NumPy、部分 Conda 環境的 FFT 後端皆採 forward 無縮放、inverse 除以 N²。
fft = np.fft.rfft2
ifft = np.fft.irfft2


@dataclass(frozen=True)
class Physics:
    phi0: float = 0.4
    chi: float = 4.
    mp: float = 1.
    ms: float = 1.
    M: float = 1.
    kappa: float = 7.63e-5
    amplitude: float = .005

    def __post_init__(self):
        if not all(np.isfinite(v) for v in asdict(self).values()):
            raise ValueError("nonfinite parameter")
        if not (0 <= self.amplitude < min(self.phi0, 1-self.phi0)):
            raise ValueError("initial volume fraction outside (0,1)")
        if min(self.mp, self.ms, self.M, self.kappa) <= 0:
            raise ValueError("mp, ms, M, kappa must be positive")

    @property
    def spinodal(self):
        # (8) 這是給定組成的 spinodal，非所有組成共用的臨界值。
        return .5*(1/(self.mp*self.phi0) + 1/(self.ms*(1-self.phi0)))

    def density(self, u):
        return (u*np.log(u)/self.mp + (1-u)*np.log1p(-u)/self.ms
                + self.chi*u*(1-u))

    def df(self, u):
        # (4), (15) 保留常數項。mp != ms 時，這項會影響 PINN 的 μ。
        return ((np.log(u)+1)/self.mp - (np.log1p(-u)+1)/self.ms
                + self.chi*(1-2*u))

    def linear_theory(self):
        """最快成長波的 e-folding 時間及波長。"""
        d = self.chi - self.spinodal
        if d <= 0:
            return np.nan, np.nan
        return self.kappa/(self.M*d*d), 2*np.pi*np.sqrt(self.kappa/d)


class CH:
    """式 (5) 的非線性隱式解，以及只隱式處理梯度項的快速版本。"""
    def __init__(self, p=Physics(), n=256, dt=4e-9, method='implicit',
                 seed=42, tol=1e-11, max_iter=100):
        if n < 8 or n % 2 or not np.isfinite(dt) or dt <= 0:
            raise ValueError("choose an even N >= 8 and finite positive dt")
        if method not in ('implicit', 'semi', 'fast'):
            raise ValueError(method)
        self.p, self.n, self.dt, self.method = p, n, dt, method
        self.tol, self.max_iter = tol, max_iter
        # (6),(7) 負頻率由 fftfreq 排列，最後一軸只存實數場的一半頻譜。
        k = 2*np.pi*np.fft.fftfreq(n, 1/n)
        self.q2 = k[:, None]**2 + k[None, :n//2+1]**2
        self.a = dt*p.M*self.q2
        self.b = 1 + self.a*p.kappa*self.q2
        noise = np.random.default_rng(seed).uniform(-1., 1., (n, n))
        noise -= noise.mean()
        self.u = p.phi0 + p.amplitude*noise/max(1., abs(noise).max())
        self.h = fft(self.u)
        self.steps = self.subdivisions = self.iterations = 0
        self.max_stabilizer = 0.

    def energy(self):
        # 與 (14) 相容的 κ/2 |∇φ|²，利用週期分部積分避免 Nyquist 一階導數歧義。
        return (self.p.density(self.u) + .5*self.p.kappa*self.u*ifft(self.q2*self.h)).mean()

    def _trial(self, u, h, level):
        """以輸入場當初猜。在頻域固定零模，永不裁剪已接受的 φ。"""
        p = self.p
        if level:
            a = self.a/(2**level)
            b = 1+a*p.kappa*self.q2
        else:
            a, b = self.a, self.b
        # S 乘上新舊值差。implicit 收斂後 S 精確相消，fast 只做一次迭代。
        s = 0.
        if self.method != 'semi':
            lo, hi = u.min(), u.max()
            curvature = max(1/(p.mp*z) + 1/(p.ms*(1-z)) for z in (lo, hi))-2*p.chi
            s = max(0., .65*curvature)
            if level:
                s = max(s, 2.**level)
        self.max_stabilizer = max(self.max_stabilizer, s)
        denom = b + a*s
        v = u
        for j in range(self.max_iter):
            # [1 + Δt M q² (κq² + S)] v_new = u - Δt M q² [f'(v) - S v]
            hh = (h - a*fft(p.df(v) - s*v))/denom
            w = ifft(hh)
            self.iterations += 1
            if not (w.min() > 0. and w.max() < 1.):
                return None
            if self.method != 'implicit':
                return w, hh
            if np.max(abs(w-v)) < self.tol:
                # 驗算未加 S 的隱式方程，殘差以線性算子預調節。
                residual = ifft((b*hh-h+a*fft(p.df(w)))/b)
                if np.max(abs(residual)) <= self.tol:
                    return w, hh
            v = w
        return None

    def _safe(self, u, h, level=0):
        result = self._trial(u, h, level)
        if result is not None:
            return result
        if level >= 18:
            raise FloatingPointError("solver failed at step %d; refine grid or decrease dt" % self.steps)
        # 遇到對數定義域或不收斂問題，將原時間步切成兩段，保持總物理時間不變。
        self.subdivisions += 1
        u1, h1 = self._safe(u, h, level+1)
        return self._safe(u1, h1, level+1)

    def advance(self, steps=1):
        if steps < 0:
            raise ValueError("cannot integrate backwards")
        for _ in range(steps):
            self.u, self.h = self._safe(self.u, self.h)
            self.steps += 1
        return self.u
