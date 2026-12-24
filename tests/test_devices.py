"""GPU selection: the engine process is restricted to one card before CUDA starts."""

import os
from types import SimpleNamespace

import pytest

from relayvsr_studio import paths
from relayvsr_studio.engine import devices
from relayvsr_studio.engine.devices import PhysicalGpu

CARDS = [
    PhysicalGpu(0, "NVIDIA GeForce RTX 5070 Ti", "GPU-11111111-aaaa-bbbb-cccc-000000000001", 16 << 30, 15 << 30),
    PhysicalGpu(1, "NVIDIA GeForce RTX 5080", "GPU-22222222-aaaa-bbbb-cccc-000000000002", 16 << 30, 12 << 30),
]


def test_resolve_accepts_index_uuid_and_unique_prefix():
    assert devices.resolve("1", CARDS) is CARDS[1] and devices.resolve(0, CARDS) is CARDS[0]
    assert devices.resolve(CARDS[1].uuid, CARDS) is CARDS[1]
    assert devices.resolve(CARDS[1].uuid[4:].upper(), CARDS) is CARDS[1]  # torch reports it without the prefix
    assert devices.resolve("GPU-2222", CARDS) is CARDS[1]
    assert devices.resolve("GPU-", CARDS) is None  # ambiguous
    for nothing in (None, "", "auto", "AUTO", "7", "GPU-9999"):
        assert devices.resolve(nothing, CARDS) is None


def test_selection_exposes_exactly_one_card_by_uuid():
    """Indices mean different cards to CUDA (fastest first) and NVML (PCI order); UUIDs do not."""
    environ = {}
    chosen, warning = devices.apply_selection("1", environ, CARDS)
    assert chosen is CARDS[1] and warning is None
    assert environ == {"CUDA_VISIBLE_DEVICES": CARDS[1].uuid}

    environ = {"CUDA_VISIBLE_DEVICES": "0"}  # set by the user: untouched when the app has no selection
    assert devices.apply_selection("", environ, CARDS) == (None, None)
    assert devices.apply_selection("auto", environ, CARDS) == (None, None)
    assert environ == {"CUDA_VISIBLE_DEVICES": "0"}


def test_missing_card_falls_back_with_a_warning():
    """A card that was removed must not leave the engine without any GPU."""
    environ = {}
    chosen, warning = devices.apply_selection("GPU-deadbeef", environ, CARDS)
    assert chosen is None and "not found" in warning and "RTX 5080" in warning and environ == {}
    chosen, warning = devices.apply_selection("1", environ, [])
    assert chosen is None and "no NVIDIA GPU" in warning and environ == {}


def test_card_dictionary_and_uuid_comparison():
    assert CARDS[1].to_dict() == {"index": 1, "name": "NVIDIA GeForce RTX 5080", "uuid": CARDS[1].uuid, "total_gib": 16.0, "free_gib": 12.0}
    assert devices.same_uuid("GPU-ABC", "abc") and not devices.same_uuid("", "") and not devices.same_uuid("GPU-abc", "abd")
    assert devices.SELECTION_ENV == paths.GPU_ENV == "RELAYVSR_GPU"


def test_list_gpus_without_nvml_is_empty(monkeypatch):
    import builtins

    real_import = builtins.__import__

    def no_nvml(name, *args, **kwargs):
        if name == "pynvml":
            raise ImportError("no NVML here")
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", no_nvml)
    assert devices.list_gpus() == []


def test_list_gpus_reads_nvml(monkeypatch):
    import sys

    calls = []
    fake = SimpleNamespace(
        nvmlInit=lambda: calls.append("init"),
        nvmlShutdown=lambda: calls.append("shutdown"),
        nvmlDeviceGetCount=lambda: 2,
        nvmlDeviceGetHandleByIndex=lambda index: index,
        nvmlDeviceGetName=lambda handle: [b"NVIDIA GeForce RTX 5070 Ti", "NVIDIA GeForce RTX 5080"][handle],  # bytes in old bindings
        nvmlDeviceGetUUID=lambda handle: [b"GPU-1", "GPU-2"][handle],
        nvmlDeviceGetMemoryInfo=lambda handle: SimpleNamespace(total=16 << 30, free=(15 - handle) << 30),
    )
    monkeypatch.setitem(sys.modules, "pynvml", fake)
    cards = devices.list_gpus()
    assert [(card.index, card.name, card.uuid) for card in cards] == [(0, "NVIDIA GeForce RTX 5070 Ti", "GPU-1"), (1, "NVIDIA GeForce RTX 5080", "GPU-2")]
    assert cards[1].free_bytes == 14 << 30 and calls == ["init", "shutdown"]


# ------------------------------------------------------------------ free VRAM of the right card

torch = pytest.importorskip("torch")


@pytest.fixture
def gpu_module(monkeypatch):
    from relayvsr_studio.engine import gpu

    monkeypatch.setattr(gpu, "_nvml_ordinals", {})
    monkeypatch.setattr(gpu.devices, "list_gpus", lambda: CARDS)
    monkeypatch.delenv("CUDA_VISIBLE_DEVICES", raising=False)
    return gpu


def test_cuda_device_is_matched_to_nvml_by_uuid(gpu_module, monkeypatch):
    """CUDA device 0 is the fastest card, which need not be NVML device 0."""
    import uuid

    properties = SimpleNamespace(uuid=uuid.UUID("22222222-aaaa-bbbb-cccc-000000000002"), name="NVIDIA GeForce RTX 5080")
    monkeypatch.setattr(torch.cuda, "get_device_properties", lambda index: properties)
    assert gpu_module.nvml_ordinal(0) == 1  # the RTX 5080, although it is listed second by NVML


def test_matching_falls_back_to_the_visible_uuid_then_the_name(gpu_module, monkeypatch):
    monkeypatch.setattr(torch.cuda, "get_device_properties", lambda index: SimpleNamespace(uuid="", name="unknown"))
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", CARDS[1].uuid)
    assert gpu_module.nvml_ordinal(0) == 1
    gpu_module._nvml_ordinals.clear()
    monkeypatch.delenv("CUDA_VISIBLE_DEVICES")
    monkeypatch.setattr(torch.cuda, "get_device_properties", lambda index: SimpleNamespace(name="NVIDIA GeForce RTX 5070 Ti"))
    assert gpu_module.nvml_ordinal(0) == 0
    gpu_module._nvml_ordinals.clear()
    monkeypatch.setattr(torch.cuda, "get_device_properties", lambda index: SimpleNamespace(name="something else"))
    assert gpu_module.nvml_ordinal(0) is None  # two cards and no way to tell: do not guess


def test_free_memory_comes_from_the_matched_card(gpu_module, monkeypatch):
    import sys

    monkeypatch.setattr(gpu_module, "nvml_ordinal", lambda index=0: 1)
    fake = SimpleNamespace(
        nvmlInit=lambda: None,
        nvmlShutdown=lambda: None,
        nvmlDeviceGetHandleByIndex=lambda index: index,
        nvmlDeviceGetMemoryInfo=lambda handle: SimpleNamespace(total=16 << 30, free=(3 if handle == 0 else 12) << 30),
    )
    monkeypatch.setitem(sys.modules, "pynvml", fake)
    assert gpu_module.query_memory(0) == (12 << 30, 16 << 30)  # used to read NVML device 0: 3 GiB of another card
    monkeypatch.setattr(gpu_module, "nvml_ordinal", lambda index=0: None)
    monkeypatch.setattr(torch.cuda, "mem_get_info", lambda index: (5 << 30, 8 << 30))
    assert gpu_module.query_memory(0) == (5 << 30, 8 << 30)  # unknown card: CUDA's own figure rather than a wrong card


def test_cli_gpu_option_selects_before_the_engine_is_imported(monkeypatch, capsys):
    from relayvsr_studio import cli

    monkeypatch.setattr(devices, "list_gpus", lambda: CARDS)
    monkeypatch.delenv("CUDA_VISIBLE_DEVICES", raising=False)
    cli._select_gpu("1")
    assert os.environ["CUDA_VISIBLE_DEVICES"] == CARDS[1].uuid and "RTX 5080" in capsys.readouterr().err
    monkeypatch.delenv("CUDA_VISIBLE_DEVICES")
    cli._select_gpu("9")
    assert "CUDA_VISIBLE_DEVICES" not in os.environ and "not found" in capsys.readouterr().err
