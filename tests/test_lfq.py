import torch

from nanochat.autoencoder import LFQ


def test_lfq_maps_four_channel_latents_to_4096_indices_and_back():
    lfq = LFQ(latent_channels=4, codebook_size=4096)
    z = torch.randn(17, 4)

    z_q, indices = lfq(z)
    decoded = lfq.indices_to_latents(indices)

    assert lfq.num_bits == 12
    assert z_q.shape == (17, 4)
    assert indices.shape == (17,)
    assert indices.min() >= 0
    assert indices.max() < 4096
    assert decoded.shape == (17, 4)


def test_lfq_indices_bits_round_trip():
    lfq = LFQ(latent_channels=4, codebook_size=4096)
    indices = torch.tensor([0, 1, 2, 4095])

    bits = lfq.indices_to_bits(indices)
    recovered = lfq.bits_to_indices(bits)

    assert bits.shape == (4, 12)
    assert recovered.tolist() == indices.tolist()
    assert lfq.indices_to_bits(indices, signed=True).min() == -1
    assert lfq.indices_to_bits(indices, signed=True).max() == 1


def test_lfq_straight_through_estimator_allows_gradients():
    lfq = LFQ(latent_channels=4, codebook_size=4096)
    z = torch.randn(8, 4, requires_grad=True)

    z_q, _ = lfq(z)
    loss = z_q.square().mean()
    loss.backward()

    assert z.grad is not None
    assert lfq.to_bits.weight.grad is not None
    assert lfq.from_bits.weight.grad is not None


def test_lfq_usage_loss_penalizes_collapsed_codebook_more_than_uniform_usage():
    lfq = LFQ(latent_channels=4, codebook_size=4096)
    collapsed = torch.zeros(4096, dtype=torch.long)
    uniform = torch.arange(4096, dtype=torch.long)

    collapsed_loss = lfq.codebook_usage_loss(collapsed)
    uniform_loss = lfq.codebook_usage_loss(uniform)

    assert collapsed_loss > uniform_loss
    assert torch.isclose(uniform_loss, torch.tensor(0.0), atol=1e-6)
