"""Test provider override in AgentConfig.auto_load()"""
import os
import pytest
from flagscale_agent.react.config import AgentConfig


@pytest.mark.parametrize("role", [None, "sample/editor"])
@pytest.mark.parametrize("explicit_path", [False, True])
def test_cli_uses_configured_provider_for_parent_and_child(monkeypatch, tmp_path, role, explicit_path):
    from typer.testing import CliRunner
    from unittest.mock import Mock
    from flagscale_agent.cli import app
    from flagscale_agent.react import agent

    config = tmp_path / "agent.yaml"
    config.write_text("provider: openai\nmodel: configured\nbase_url: https://model.invalid/v1\n")
    monkeypatch.setenv("FLAGSCALE_AGENT_CONFIG", str(config))
    monkeypatch.setenv("OPENAI_API_KEY", "test")
    monkeypatch.delenv("FLAGSCALE_SKILL_ROLE", raising=False)
    if role:
        monkeypatch.setenv("FLAGSCALE_SKILL_ROLE", role)
    worker = Mock()
    monkeypatch.setattr(agent, "WorkerAgent", worker)
    args = ["--config", str(config)] if explicit_path else []
    result = CliRunner().invoke(app, [*args, "test"])
    assert result.exit_code == 0, result.exception
    cfg = worker.call_args.args[0]
    assert (cfg.provider, cfg.model, cfg.base_url, cfg.api_key) == (
        "openai", "configured", "https://model.invalid/v1", "test",
    )


def test_provider_override_openai(monkeypatch, tmp_path):
    """Test that provider='openai' override correctly switches to OpenAI config."""
    # Set up environment
    monkeypatch.setenv("OPENAI_API_KEY", "sk-test-openai-key")
    monkeypatch.setenv("OPENAI_BASE_URL", "https://api.openai.com/v1")
    monkeypatch.setenv("ANTHROPIC_AUTH_TOKEN", "sk-test-anthropic-key")
    monkeypatch.delenv("FLAGSCALE_AGENT_CONFIG", raising=False)
    
    # Mock get_config_path to return non-existent path
    import flagscale_agent.react.paths as paths_module
    monkeypatch.setattr(
        paths_module, 
        "get_config_path", 
        lambda: str(tmp_path / "nonexistent.yaml")
    )
    
    # Test default (should be anthropic)
    cfg_default = AgentConfig.auto_load()
    assert cfg_default.provider == "anthropic"
    assert cfg_default.api_key == "sk-test-anthropic-key"
    
    # Test with provider='openai' override
    cfg_openai = AgentConfig.auto_load(provider="openai")
    assert cfg_openai.provider == "openai"
    assert cfg_openai.api_key == "sk-test-openai-key"
    assert cfg_openai.base_url == "https://api.openai.com/v1"
    assert cfg_openai.model == "gpt-4o"  # Default OpenAI model


def test_provider_override_with_model(monkeypatch, tmp_path):
    """Test that model override also works with provider override."""
    monkeypatch.setenv("OPENAI_API_KEY", "sk-test-key")
    monkeypatch.delenv("FLAGSCALE_AGENT_CONFIG", raising=False)
    
    import flagscale_agent.react.paths as paths_module
    monkeypatch.setattr(
        paths_module,
        "get_config_path",
        lambda: str(tmp_path / "nonexistent.yaml")
    )
    
    cfg = AgentConfig.auto_load(provider="openai", model="gpt-4o-mini")
    assert cfg.provider == "openai"
    assert cfg.model == "gpt-4o-mini"
    assert cfg.api_key == "sk-test-key"


def test_provider_override_without_api_key(monkeypatch, tmp_path):
    """Test that provider override without API key sets api_key to None."""
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    monkeypatch.delenv("ANTHROPIC_AUTH_TOKEN", raising=False)
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    monkeypatch.delenv("FLAGSCALE_AGENT_CONFIG", raising=False)
    
    import flagscale_agent.react.paths as paths_module
    monkeypatch.setattr(
        paths_module,
        "get_config_path",
        lambda: str(tmp_path / "nonexistent.yaml")
    )
    
    cfg = AgentConfig.auto_load(provider="openai")
    assert cfg.provider == "openai"
    assert cfg.api_key is None
