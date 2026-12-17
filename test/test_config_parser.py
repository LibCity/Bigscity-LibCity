import shutil
from pathlib import Path

import pytest
import torch

from libcity.config import ConfigParser


@pytest.mark.parametrize('cuda_available, extra_args, device, cuda_devices', [
    (False, {}, 'cpu', []),
    (True, {'gpu': False}, 'cpu', []),
    (True, {'gpu_id': 2}, 'cuda:2', [2]),
])
def test_config_parser_device(tmpdir, monkeypatch, cuda_available, extra_args, device, cuda_devices):
    source_config = Path(__file__).resolve().parents[1] / 'libcity' / 'config'
    config_dir = tmpdir.mkdir('libcity').join('config')
    shutil.copytree(str(source_config), str(config_dir))
    tmpdir.mkdir('raw_data').mkdir('METR_LA').join('config.json').write('{}')
    monkeypatch.chdir(tmpdir)

    selected = []
    monkeypatch.setattr(torch.cuda, 'is_available', lambda: cuda_available)
    monkeypatch.setattr(torch.cuda, 'set_device', selected.append)
    config = ConfigParser('traffic_state_pred', 'GRU', 'METR_LA', other_args=extra_args)

    assert str(config['device']) == device
    assert selected == cuda_devices
