import torch
from transformers import RobertaConfig, RobertaModel

from model import ToxicityClassifier, load_model, save_model


def _mock_tiny_roberta(monkeypatch):
    """Replaces 125M roberta-base download with a tiny 2-layer config for fast unit tests."""
    tiny_cfg = RobertaConfig(
        vocab_size=100,
        hidden_size=16,
        num_hidden_layers=1,
        num_attention_heads=2,
        intermediate_size=32,
    )
    monkeypatch.setattr(
        RobertaModel,
        "from_pretrained",
        staticmethod(lambda *args, **kwargs: RobertaModel(tiny_cfg)),
    )


def test_toxicity_classifier_forward_shape(monkeypatch):
    _mock_tiny_roberta(monkeypatch)
    model = ToxicityClassifier(dropout_rate=0.0, num_classes=2)
    model.eval()

    input_ids = torch.randint(0, 100, (4, 12))
    attention_mask = torch.ones_like(input_ids)
    logits = model(input_ids, attention_mask)

    assert logits.shape == (4, 2)


def test_save_and_load_model_roundtrip(tmp_path, monkeypatch):
    _mock_tiny_roberta(monkeypatch)
    torch.manual_seed(0)
    model = ToxicityClassifier(dropout_rate=0.0, num_classes=2)
    model.eval()

    weights_path = str(tmp_path / "weights" / "clf.pt")
    save_model(model, weights_path)

    loaded = load_model(weights_path, device=torch.device("cpu"), dropout_rate=0.0)
    loaded.eval()

    input_ids = torch.randint(0, 100, (2, 10))
    attention_mask = torch.ones_like(input_ids)
    with torch.no_grad():
        assert torch.allclose(model(input_ids, attention_mask), loaded(input_ids, attention_mask))


def test_load_model_strips_dataparallel_module_prefix(tmp_path, monkeypatch):
    _mock_tiny_roberta(monkeypatch)
    model = ToxicityClassifier()
    prefixed_state = {f"module.{k}": v for k, v in model.state_dict().items()}

    weights_path = str(tmp_path / "dp_clf.pt")
    torch.save(prefixed_state, weights_path)

    loaded = load_model(weights_path, device=torch.device("cpu"))
    assert isinstance(loaded, ToxicityClassifier)