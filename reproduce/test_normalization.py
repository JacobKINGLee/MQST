"""CPU checks for short-term global and long-term per-variable normalization."""
import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

from runtime import ROOT, np, torch, read, resolve, objective, evaluate
from lib.dataloader import get_dataloader_stamp
from lib.normalization import StandardScaler
from lib.add_window import WindowDataset


class LastValue(torch.nn.Module):
    def forward(self, x, calendar):
        return x[:, -1:, :, :1].expand(-1, calendar.shape[1], -1, -1)


class ScalingTests(unittest.TestCase):
    def test_manifest(self):
        for job in read(ROOT / 'configs/experiments.json'):
            args, _, _ = resolve(job, dict(data_root='data', device='cpu'))
            long_term = job['dataset'] in {
                'ETTh1', 'ETTh2', 'ETTm1', 'ETTm2', 'weather', 'solar', 'electricity'}
            self.assertEqual(args.column_wise, long_term)
            self.assertEqual(job['reported_scale'], 'standardized' if long_term else 'original')

    def test_split_and_constant(self):
        values = np.arange(100, dtype=np.float32)
        raw = np.stack([values, values * 100 + 5, np.ones_like(values)], axis=1)[..., None]
        raw[60:] += 500
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / 'sample.npy'
            np.save(path, raw)
            for per_variable in (False, True):
                args = SimpleNamespace(data='sample', data_path=str(path), lag=3, horizon=2,
                                       column_wise=per_variable, val_ratio=.2, test_ratio=.2,
                                       batch_size=4, steps_per_day=24)
                train, val, test, sc = get_dataloader_stamp(args)
                axes = (0, 2) if per_variable else None
                np.testing.assert_allclose(sc.mean, raw[:60].mean(axis=axes))
                sd = raw[:60].std(axis=axes)
                np.testing.assert_allclose(sc.std, np.where(sd == 0, 1, sd))
                self.assertEqual(isinstance(json.loads(json.dumps(sc.metadata()))['std'], list), per_variable)
                for loader, start in ((train, 0), (val, 60), (test, 80)):
                    x = loader.dataset[0][0][..., :1]
                    torch.testing.assert_close(sc.inverse_transform(x), torch.tensor(raw[start:start+3]),
                                               rtol=1e-5, atol=2e-4)

    def test_losses_and_gradients(self):
        sc = StandardScaler([2, 10, 1], [2, 5, 10])
        p = torch.tensor([[[[1.], [-2.], [4.]]]], requires_grad=True)
        y = torch.zeros_like(p)
        loss = objective(p, y, sc, dict(loss='mae_original'))
        self.assertAlmostEqual(loss.item(), (2 + 10 + 40) / 3, places=5)
        loss.backward()
        torch.testing.assert_close(p.grad.flatten(), torch.tensor([2., -5., 10.]) / 3)
        self.assertEqual(objective(p, y, sc, dict(loss='mse_standardized')).item(), 7.)
        shared = StandardScaler(8, 2)
        torch.testing.assert_close(shared.original_mae(p, y), p.abs().mean() * 2)
        with self.assertRaises(ValueError):
            sc.inverse_transform(np.zeros((1, 2, 4, 1)))

    def test_streaming_inverse_and_origin_losses(self):
        raw = np.array([[0, 10, 40], [2, 0, 60], [4, 30, 0], [0, 40, 100],
                        [8, 0, 0], [10, 60, 140], [12, 70, 160]], np.float32)[..., None]
        sc = StandardScaler([2, 10, 40], [2, 5, 20])
        z = sc.transform(raw)
        ds = WindowDataset(z, 2, 2, 100)
        loader = torch.utils.data.DataLoader(ds, batch_size=3)
        with tempfile.TemporaryDirectory() as tmp:
            for scale, values in [('original', raw), ('standardized', z)]:
                job = dict(model='Toy', reported_scale=scale, history=2, horizon=2)
                metrics = evaluate(LastValue(), job, loader, sc, 'cpu', Path(tmp))
                t = np.stack([values[i+2:i+4] for i in range(len(ds))])
                e = values[1:1+len(ds), None] - t
                with np.load(Path(tmp) / 'origin_losses.npz') as data:
                    np.testing.assert_allclose(data['mae'], np.abs(e).mean((1, 2, 3)))
                    np.testing.assert_allclose(data['mse'], (e**2).mean((1, 2, 3)))
                if scale == 'original':
                    expected = 100 * np.abs(e[t != 0] / t[t != 0]).astype(float).mean()
                    self.assertAlmostEqual(metrics[scale]['overall']['mape_percent'], expected, places=4)


if __name__ == '__main__':
    unittest.main()
