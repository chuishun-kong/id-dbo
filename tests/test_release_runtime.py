"""Check runner imports and the distributed, non-checkpoint input contract."""
import importlib

import pytest

from src.experiment_system.runtime import (
    _required_input_paths,
    discover_experiments,
    experiment_dir_for,
)


CONFIGS = discover_experiments()


@pytest.mark.parametrize('experiment_id', sorted(CONFIGS))
def test_runner_imports_without_manuscript_tools(experiment_id):
    runner = CONFIGS[experiment_id]['model']['runner']
    module, name = runner.split(':')
    assert callable(getattr(importlib.import_module(module), name))


@pytest.mark.parametrize('experiment_id', sorted(CONFIGS))
def test_non_checkpoint_required_inputs_are_distributed(experiment_id):
    paths = _required_input_paths(CONFIGS[experiment_id], experiment_dir_for(experiment_id))
    missing = [str(path) for path in paths if 'checkpoints' not in path.parts and not path.exists()]
    assert not missing, missing
