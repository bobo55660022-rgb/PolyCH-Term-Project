"""Two-snapshot inverse, ridge baseline and a tiny trainable periodic CNN in NumPy."""
import numpy as np
from research.phase import CH, Physics
from research.morphology import euler
from experiment import csv_write

DT = 2e-7
KAPPA = 7.63e-5
TRAIN = (3., 3.4, 3.8, 4.2, 4.6)
TEST = (3.2, 3.6, 4., 4.4)
TRAIN_SEEDS = tuple(range(10, 16))
TEST_SEEDS = (71, 72, 73, 74)
# Freeze these before the last evaluation. Do not use them for model selection.
HOLDOUT = (3.15, 3.55, 3.95, 4.35)
HOLDOUT_SEEDS = (201, 202, 203, 204)


def invert(a, b, delta, kappa=KAPPA, mobility=1., cutoff=None):
    """Least squares on nonconstant modes. m_p = m_s = 1, semi-implicit gradient."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    if a.ndim != 2 or a.shape != b.shape or a.shape[0] != a.shape[1]:
        raise ValueError('two equal square fields required')
    if not (np.isfinite([delta,kappa,mobility]).all() and min(delta,kappa,mobility)>0
            and np.all((a>0)&(a<1)) and np.all((b>0)&(b<1))):
        raise ValueError('positive time and coefficients, 0 < phi < 1 required')
    n = len(a)
    k = 2*np.pi*np.fft.fftfreq(n, d=1/n)
    k2 = k[:,None]**2 + k[None,:]**2
    used = k2 > 0
    if cutoff is not None:
        used &= k2 <= (2*np.pi*cutoff)**2
    # Finite-step model y = chi*x. Avoid amplifying tiny q by dividing by q².
    scale = delta*mobility*k2[used]
    A, B, g = [np.fft.fft2(f)[used] for f in (a,b,np.log(a/(1-a)))]
    x = 2*scale*A
    y = B-A + scale*(g+kappa*k2[used]*B)
    den = np.vdot(x,x).real
    if den < 1e-24:
        raise ValueError('uniform field or no informative modes')
    return float(np.vdot(x,y).real/den)


def samples(values, seeds, lag, noise, n=32):
    images, labels, estimates = [], [], []
    for chi in values:
        for seed in seeds:
            model = CH(Physics(chi=chi),n=n,dt=DT,method='semi',seed=seed)
            a = model.advance(60).copy()
            b = model.advance(lag).copy()
            if model.subdivisions:
                raise ArithmeticError('unexpected substep')
            # Equal noise draws across concentrations, with separate train/test seeds.
            rng = np.random.default_rng(2000+seed)
            a, b = np.stack([a,b]) + rng.normal(0,noise,(2,n,n))
            estimates.append(invert(a,b,lag*DT))
            labels.append(chi)
            images.append([a,b])
    return np.asarray(images), np.asarray(labels), np.array(estimates)


def features(x):
    blocks = []
    for field in x.transpose(1,0,2,3):
        centered = field-.4
        mask = centered > .002
        blocks += [centered.std((1,2)), np.abs(centered).mean((1,2)),
                   np.mean(np.abs(field-np.roll(field,1,1)),(1,2)),
                   mask.mean((1,2)), np.array([euler(m) for m in mask])]
    return np.stack(blocks,axis=1)


def ridge(x, y, test):
    a, b = features(x), features(test)
    scale = np.maximum(a.std(0),1e-12)
    design = (a-a.mean(0))/scale
    w = np.linalg.solve(design.T@design+.1*np.eye(a.shape[1]),design.T@(y-y.mean()))
    return (b-a.mean(0))/scale@w + y.mean()


def patches(x):
    # Every other pixel is a convolution centre. Periodic 3×3 patches, stride 2.
    return np.concatenate([np.roll(x,(i,j),(2,3))[:,:,::2,::2]
                           for i in (-1,0,1) for j in (-1,0,1)],axis=1
                         ).transpose(0,2,3,1).reshape(len(x),-1,9*x.shape[1])


def cnn(x, y, test, epochs=150, squared=True):
    """Learn six filters and a scalar head using exact backpropagation and Adam."""
    z, t = [patches((v-.4)/x.std()) for v in (x,test)]
    rng = np.random.default_rng(801)
    w = rng.normal(0,.2,(z.shape[-1],6))
    b = np.zeros(6)
    head = rng.normal(0,.2,6)
    bias = np.array([y.mean()])
    params = [w,b,head,bias]
    m = [np.zeros_like(u) for u in params]
    v = [np.zeros_like(u) for u in params]
    for k in range(1,epochs+1):
        h = np.tanh(z@w+b)
        # Squared responses keep positive/negative fluctuations from cancelling.
        pooled = (h*h if squared else h).mean(1)
        dy = (pooled@head+bias-y)*2/len(y)
        dh = (dy[:,None,None]*head)*(2*h if squared else 1)*(1-h*h)/z.shape[1]
        grads = [(z.transpose(0,2,1)@dh).sum(0),dh.sum((0,1)),
                 pooled.T@dy,np.array([dy.sum()])]
        for i,g in enumerate(grads):
            m[i] = .9*m[i]+.1*g
            v[i] = .999*v[i]+.001*g*g
            params[i] -= .025*(m[i]/(1-.9**k))/(np.sqrt(v[i]/(1-.999**k))+1e-8)
    response = np.tanh(t@w+b)
    return (response**2 if squared else response).mean(1)@head+bias


def benchmark(out, held_out=False):
    values, seeds = (HOLDOUT, HOLDOUT_SEEDS) if held_out else (TEST, TEST_SEEDS)
    rows, details, pooling = [], [], []
    for lag in (1, 10):
        for noise in (0., 1e-4):
            x,y,_ = samples(TRAIN,TRAIN_SEEDS,lag,noise)
            test,truth,estimate = samples(values,seeds,lag,noise)
            predictions = {'physics2':estimate}
            for depth in (1,2):
                for model in (ridge,cnn):
                    # Single snapshot uses the later observation only.
                    predictions[model.__name__+str(depth)] = model(
                        x[:,-depth:],y,test[:,-depth:])
            for squared in (False, True):
                control = dict(lag=lag,noise=noise,squared=int(squared),epochs=150)
                for depth in (1,2):
                    tag = 'cnn'+str(depth)
                    estimate_cnn = predictions[tag] if squared else cnn(
                        x[:,-depth:],y,test[:,-depth:],squared=False)
                    control[tag] = np.abs(estimate_cnn-truth).mean()
                pooling.append(control)
            row = dict(lag=lag,noise=noise,n=len(test))
            for name, pred in predictions.items():
                row[name] = np.abs(pred-truth).mean()
            for i,target in enumerate(truth):
                details.append(dict(lag=lag,noise=noise,truth=target,
                                    seed=seeds[i%len(seeds)],
                                    **{k:p[i] for k,p in predictions.items()}))
            print(row,flush=True)
            rows.append(row)
    csv_write(out/'mae.csv',rows)
    csv_write(out/'predictions.csv',details)
    csv_write(out/'pooling.csv',pooling)
    return rows
