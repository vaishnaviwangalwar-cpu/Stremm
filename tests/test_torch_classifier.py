import math

import pytest

from stremm.adapter import validate_contract

torch = pytest.importorskip("torch")


def classifier():
    from stremm.wrappers.torch_classifier import TorchClassifierAdapter

    model = torch.nn.Linear(2, 2, bias=False)
    with torch.no_grad():
        model.weight.zero_()
    return TorchClassifierAdapter(model)


def test_contract_and_uniform_loss():
    adapter = classifier()
    validate_contract(adapter, [1, 0], 1)
    assert adapter.loss([1, 0], 1) == pytest.approx(math.log(2))
    assert adapter.model.training


def test_clone_learns_both_examples_independently():
    original = classifier()
    original.model.eval()
    twin = original.clone()
    twin.update([([1, 0], 1), ([0, 1], 0)])
    assert not twin.model.training
    assert twin.predict([1, 0]) == 1
    assert twin.loss([0, 1], 0) < math.log(2)
    assert original.predict([1, 0]) == 0
    assert torch.count_nonzero(original.model.weight) == 0


def test_bad_input_restores_training_mode():
    adapter = classifier()
    with pytest.raises(ValueError, match="flat"):
        adapter.predict([[1, 2]])
    assert adapter.model.training


@pytest.mark.parametrize("label", [-100, 2, 0.5])
def test_invalid_class_is_not_ignored(label):
    adapter = classifier()
    with pytest.raises(ValueError, match="class"):
        adapter.loss([1, 0], label)
    with pytest.raises(ValueError, match="class"):
        adapter.update([([1, 0], label)])
    assert torch.count_nonzero(adapter.model.weight) == 0
