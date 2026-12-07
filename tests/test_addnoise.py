"""Run from the installed project with python -m unittest discover -s tests."""

import unittest

import torch
from torch.utils.data import DataLoader, TensorDataset

from AddNoise import AddNoise


class TestAddNoise(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        # 构造相关特征，使 white 信道的旋转也能被检验。
        generator = torch.Generator().manual_seed(42)
        x = torch.randn(128, 4, generator=generator, dtype=torch.float64)
        x[:, 1] += 1.5 * x[:, 0]
        cls.inputs = x.reshape(-1, 1, 2, 2)
        dataset = TensorDataset(cls.inputs, torch.zeros(len(x), dtype=torch.long))
        cls.loader = DataLoader(dataset, batch_size=32)
        cls.beta = torch.tensor([1., 2., 4., 8.], dtype=x.dtype)
        cls.covariance = torch.cov(x.T)

    def fit(self, channel, capacity=1.0):
        options = {"beta": self.beta} if channel == "personalized" else {}
        return AddNoise(self.loader, channelcapacity=capacity,
                        channel_category=channel, **options)

    def test_training_usage(self):
        for channel in ("natural", "white", "personalized"):
            with self.subTest(channel=channel):
                layer = self.fit(channel)
                inputs, _ = next(iter(self.loader))
                inputs = inputs.float().requires_grad_()
                original = inputs.detach().clone()
                generator = torch.Generator().manual_seed(7)
                noisy = layer(inputs, generator=generator)
                self.assertEqual(noisy.shape, inputs.shape)
                self.assertEqual(noisy.device, inputs.device)
                self.assertEqual(noisy.dtype, inputs.dtype)
                self.assertTrue(noisy.isfinite().all())
                self.assertFalse(torch.equal(noisy, inputs))
                self.assertFalse(torch.equal(noisy, layer(inputs, generator=generator)))
                torch.testing.assert_close(inputs, original)
                generator.manual_seed(7)
                torch.testing.assert_close(noisy, layer.perturb(inputs, generator=generator))
                noisy.sum().backward()
                torch.testing.assert_close(inputs.grad, torch.ones_like(inputs))

    def test_capacity_controls_noise(self):
        for channel in ("natural", "white", "personalized"):
            with self.subTest(channel=channel):
                tight = self.fit(channel, capacity=0.5)
                loose = self.fit(channel, capacity=2.0)
                self.assertTrue((tight.noise_std > loose.noise_std).all())

    def test_sampled_noise_covariance(self):
        # 对全零输入采样，输出即为噪声，可直接估计各维方差和相关性。
        for channel in ("natural", "white", "personalized"):
            with self.subTest(channel=channel):
                layer = self.fit(channel)
                variance = layer.noise_std.square()
                if channel == "white":
                    expected = self.covariance / torch.expm1(
                        variance.new_tensor(2 * layer.channelcapacity / variance.numel())
                    ) + 1e-8 * torch.eye(variance.numel(), dtype=variance.dtype)
                else:
                    weights = self.beta if channel == "personalized" else torch.ones_like(variance)
                    expected = torch.diag(variance.mean() * weights / weights.mean())

                zeros = self.inputs.new_zeros(32768, 1, 2, 2)
                noise = layer(zeros, generator=torch.Generator().manual_seed(11))
                observed = torch.cov(noise.flatten(1).T)
                # 以各维标准差归一化，同时检验对角方差和非对角协方差。
                std = expected.diag().sqrt()
                error = (observed - expected) / torch.outer(std, std)
                self.assertLess(error.abs().max().item(), 0.04)


if __name__ == "__main__":
    unittest.main(verbosity=2)
