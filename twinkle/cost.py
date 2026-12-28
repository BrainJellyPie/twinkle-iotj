"""Numbers of weights and of multiplications of one window with its shuffled copy (one view)."""
import baselines, net
size = lambda m: sum(p.numel() for p in m.parameters())
print('weights: TWINKLE', size(net.Twinkle()), {k: size(baselines.Net(k)) for k in ('MLP', 'LeNet', 'ResNet', 'GRU', 'BiLSTM', 'CNN+GRU', 'TCN', 'ViT')})
N, K, J, D, V = 400, 56, 160, 40, 32                       # packets, subcarriers, frequencies in both bands, Doppler bins, delays
transform = 2 * J * N * K + 2 * J * K ** 2 + 4 * V * J * K; root = 10 * K ** 3
network = D * V * 4 * 24 * 15 + D * V // 4 * 24 * 48 * 9 + D * V // 16 * 48 * 48 * 9 + 480 * 64 + 64
total = 2 * transform + root + 2 * 3 * network
print('million multiplications: transform %.1f, inverse root %.1f, one network %.1f, window with shuffled copy %.0f (networks %.0f %%), per second %.0f' % (transform / 1e6, root / 1e6, network / 1e6, total / 1e6, 100 * 6 * network / total, total / 4e6))
