import torch

from hrisim.simulator import randomness


def draw(envs, device, seed=1, episode=0, attempt=0, stream=randomness.TASK, count=5):
    full = lambda value: torch.full((envs,), value, dtype=torch.int32, device=device)
    return randomness.Draws(seed, full(episode), full(attempt)).stream(stream).uniform(count).cpu()


def test_values_do_not_depend_on_the_number_of_environments(device):
    assert torch.equal(draw(8, device), draw(64, device)[:8])


def test_everything_else_changes_the_values(device):
    base = draw(8, device)
    for change in ({"seed": 2}, {"episode": 1}, {"attempt": 1}, {"stream": randomness.ROBOT}):
        assert not torch.isclose(base, draw(8, device, **change)).any(), change
    assert not torch.isclose(base[0], base[1]).any()


def test_values_are_spread_evenly(device):
    values = draw(20000, device)
    assert values.min() >= 0 and values.max() < 1
    assert torch.allclose(values.mean(0), torch.tensor(0.5), atol=0.02) and torch.allclose(values.std(0), torch.tensor(0.2887), atol=0.01)
    assert torch.corrcoef(values.T).fill_diagonal_(0).abs().max() < 0.05
