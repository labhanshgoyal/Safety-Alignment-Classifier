from config import AppConfig

def test_load_real_defaults_yaml():
    """Verifies config/defaults.yaml parses into typed AppConfig fields."""
    cfg = AppConfig.from_yaml("config/defaults.yaml")

    assert cfg.data.directory == "./jigsaw_toxicity_data"
    assert cfg.data.max_seq_length == 256
    assert cfg.model.name == "roberta-base"
    assert cfg.model.num_classes == 2
    assert cfg.training.batch_size == 16
    assert cfg.rl.epsilon == 0.2

def test_missing_yaml_falls_back_to_defaults():
    """Verifies missing YAML path gracefully returns default AppConfig."""
    cfg = AppConfig.from_yaml("nonexistent/config.yaml")

    assert isinstance(cfg, AppConfig)
    assert cfg.training.epochs == 3
    assert cfg.adversarial.transform_prob == 0.4


def test_custom_yaml_override(tmp_path):
    """Verifies partial YAML overrides only replace specified fields."""
    custom_file = tmp_path / "custom.yaml"
    custom_file.write_text("training:\n  epochs: 10\n  batch_size: 8\n", encoding="utf-8")

    cfg = AppConfig.from_yaml(str(custom_file))

    assert cfg.training.epochs == 10
    assert cfg.training.batch_size == 8
    # Unspecified sections keep defaults
    assert cfg.model.name == "roberta-base"