"""Run with python main.py check. No test needs a remote service."""
import tempfile
import unittest
import numpy as np
from pathlib import Path
from experiment import simulate, export, csv_read, shape, ROOT
from research.phase import CH, Physics
from research.morphology import euler
from estimate import invert, TRAIN, TEST, TRAIN_SEEDS, TEST_SEEDS, DT, HOLDOUT, HOLDOUT_SEEDS
from viewer import historical, render


class Laboratory(unittest.TestCase):
    def test_thermodynamic_derivative(self):
        p = Physics(mp=1.6)
        z = np.linspace(.03,.97,37)
        h = 1e-6
        np.testing.assert_allclose((p.density(z+h)-p.density(z-h))/(2*h),p.df(z),atol=1e-8)

    def test_mass_energy_and_domain(self):
        m, rows, u = simulate(n=64,steps=850,every=10)
        self.assertLess(m['drift'],1e-12)
        self.assertLess(m['rise'],1e-10)
        self.assertTrue(np.all((u>0)&(u<1)))
        self.assertIsNotNone(m['onset'])
        self.assertEqual(len(rows),86)

    def test_one_mode_growth_and_decay(self):
        n = 32
        # Start with a single sinusoid, so high-frequency noise cannot hide growth.
        for chi in [1.9, 3.1]:
            p = Physics(chi=chi)
            solver = CH(p,n,DT,'semi')
            k = 2*np.pi*3
            u = .4 + 1e-6*np.tile(np.cos(k*np.arange(n)/n),(n,1))
            solver.u, solver.h = u, np.fft.rfft2(u)
            ratio = solver.advance().std()/u.std()
            exact = (1+DT*k*k*2*(chi-p.spinodal))/(1+DT*p.kappa*k**4)
            self.assertAlmostEqual(ratio,exact,places=8)
            self.assertEqual(ratio>1,chi>p.spinodal)

    def test_topology(self):
        a = np.zeros((16,16))
        a[3:10,3:10] = 1
        self.assertEqual(euler(a),1)
        self.assertEqual(euler(np.roll(a,10,axis=0)),1)
        a[5:8,5:8] = 0
        self.assertEqual(euler(a),0)
        self.assertEqual(euler(np.ones_like(a)),0)
        self.assertTrue(np.isnan(shape(np.zeros_like(a),.1)[2]))

    def test_invalid_parameters(self):
        for kw in [dict(n=15),dict(steps=0),dict(chi=float('nan')),dict(phi=1),dict(seed=-2)]:
            with self.assertRaises(ValueError):
                simulate(**kw)
        with self.assertRaises(ValueError):
            invert(np.full((8,8),.4),np.full((8,8),.4),DT)
        with self.assertRaises(ValueError):
            invert(np.zeros((8,8)),np.ones((8,8)),0)

    def test_no_target_leakage(self):
        self.assertTrue(set(HOLDOUT).isdisjoint(TRAIN+TEST))
        self.assertTrue(set(HOLDOUT_SEEDS).isdisjoint(TRAIN_SEEDS+TEST_SEEDS))
        self.assertTrue(set(TRAIN).isdisjoint(TEST))
        self.assertTrue(set(TRAIN_SEEDS).isdisjoint(TEST_SEEDS))
        for chi in TEST:
            sim = CH(Physics(chi=chi),32,DT,'semi',seed=72)
            a = sim.advance(60).copy()
            b = sim.advance()
            self.assertAlmostEqual(invert(a,b,DT),chi,places=8)

    def test_roundtrip(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            output = simulate(n=32,steps=32,every=7)
            export(folder,output)
            with np.load(folder/'fields.npz',allow_pickle=False) as z:
                self.assertEqual(z['fields'].shape,(6,32,32))
                self.assertEqual(float(z['phi']),.4)
                np.testing.assert_allclose(np.diff(z['t'])[-1],4*DT)
            render(folder/'lab.html',*output)
            s = (folder/'lab.html').read_text(encoding='utf8')
            self.assertNotIn('/*PAYLOAD*/',s)
            self.assertNotIn('NaN',s)

    def test_reference_scores(self):
        h = historical()
        self.assertEqual(len(h),26)
        mape = lambda name: 100*np.mean([abs(v[name]/v['ref']-1) for v in h.values()])
        self.assertAlmostEqual(mape('edgeRate'),10.53908532,places=5)
        self.assertAlmostEqual(mape('P'),11.34495865,places=5)
        self.assertAlmostEqual(mape('chi'),56.02217879,places=5)
        self.assertTrue(all(0<=v['rho']<=1 for v in h.values()))
        # Average absolute errors across seeds vs. error of seed-average prediction.
        rows = csv_read(ROOT/'research'/'results13'/'physics.csv')
        a = [r for r in rows if r['stage']=='P']
        self.assertAlmostEqual(np.mean([float(r['err']) for r in a]),11.41300759,places=5)
        self.assertAlmostEqual(100*np.mean([abs(float(r['t'])/float(r['ref'])-1) for r in a]),mape('P'))

    def test_saved_predictions(self):
        for folder in [ROOT/'examples',ROOT/'examples'/'holdout']:
            self.verify_predictions(folder)

    def verify_predictions(self, folder):
        data = csv_read(folder/'predictions.csv')
        self.assertEqual(len(data),64)
        for r in csv_read(folder/'mae.csv'):
            g = [x for x in data if (x['lag'],x['noise'])==(r['lag'],r['noise'])]
            self.assertEqual(len(g),16)
            for label in ['physics2','ridge1','ridge2','cnn1','cnn2']:
                error = np.mean([abs(float(x[label])-float(x['truth'])) for x in g])
                self.assertAlmostEqual(error,float(r[label]),places=9)


if __name__ == '__main__':
    unittest.main()
