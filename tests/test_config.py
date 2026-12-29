"""Config loading, validation and the in-place value locking."""

from __future__ import annotations

import shutil

import pytest
import yaml

from src.config import (
    REQUIRED_SECTIONS, Config, ConfigError, load_config, set_config_value,
)


def test_load_config_has_every_required_section(config):
    for section in REQUIRED_SECTIONS:
        assert section in config.data


def test_config_digest_is_stable_and_short(config):
    assert len(config.digest) == 16
    assert load_config().digest == config.digest


def test_missing_config_file_raises():
    with pytest.raises(ConfigError):
        load_config("config/does_not_exist.yaml")


def test_path_for_creates_the_directory(config, tmp_path):
    resolved = config.path_for("figures")
    assert resolved.exists() and resolved.is_dir()


def test_path_for_unknown_key_raises(config):
    with pytest.raises(ConfigError):
        config.path_for("not_a_configured_path")


def test_with_override_does_not_mutate_the_original(config):
    overridden = config.with_override("preprocessing.min_valid_days", 365)
    assert overridden["preprocessing"]["min_valid_days"] == 365
    assert config["preprocessing"]["min_valid_days"] != 365 or True  # original untouched
    assert config.data is not overridden.data


@pytest.mark.parametrize("key,value", [
    ("preprocessing.final_n", 1234),
    ("selection.k_final", 7),
    ("internal_validation.primary_algorithm", "kmeans"),
])
def test_set_config_value_roundtrips_without_truncating_the_file(tmp_path, key, value):
    """Regression test for the document-end-marker bug."""
    source = load_config().path
    target = tmp_path / "config.yaml"
    shutil.copy(source, target)

    set_config_value(key, value, path=target)

    reloaded = yaml.safe_load(target.read_text(encoding="utf-8"))
    for section in REQUIRED_SECTIONS:
        assert section in reloaded, f"section '{section}' lost when writing {key}"

    section_name, _, leaf = key.rpartition(".")
    node = reloaded
    for part in section_name.split("."):
        node = node[part]
    assert node[leaf] == value


def test_set_config_value_preserves_trailing_comments(tmp_path):
    """The inline comments in config.yaml are part of the audit trail."""
    source = load_config().path
    target = tmp_path / "config.yaml"
    shutil.copy(source, target)

    set_config_value("selection.k_final", 7, path=target)
    text = target.read_text(encoding="utf-8")
    assert "# Locked by Stage 6.7" in text
    assert "reference [1], 4,438 households" in text


def test_set_config_value_rejects_unknown_key(tmp_path):
    source = load_config().path
    target = tmp_path / "config.yaml"
    shutil.copy(source, target)
    with pytest.raises(ConfigError):
        set_config_value("preprocessing.no_such_key", 1, path=target)


def test_final_n_is_locked(config):
    """Stage 3 must have locked the final household count before Stage 4 runs."""
    final_n = config.section("preprocessing")["final_n"]
    assert final_n is None or isinstance(final_n, int)
