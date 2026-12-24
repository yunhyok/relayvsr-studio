"""GPU enumeration and selection. This module never imports torch.

A machine with several NVIDIA cards runs the engine on exactly one of them. The card is
chosen *before* CUDA starts by exposing only that card to the process
(``CUDA_VISIBLE_DEVICES=GPU-<uuid>``), so everything inside the engine keeps addressing
``cuda:0`` and no code path has to care which physical card that is.

Cards are identified by UUID, not by index: CUDA enumerates the fastest card first by
default, while NVML / nvidia-smi list cards by PCI bus, so "GPU 1" can mean different
cards to the two. The index a user sees (and may pass on the command line) is always
the NVML one; it is translated to the UUID here.
"""

from __future__ import annotations

import logging
import os
from dataclasses import dataclass

from ..paths import GPU_ENV

log = logging.getLogger(__name__)

SELECTION_ENV = GPU_ENV  # NVML index or UUID of the card to use; empty / "auto" = CUDA's default card
VISIBLE_ENV = "CUDA_VISIBLE_DEVICES"
GIB = 1024**3


@dataclass(frozen=True)
class PhysicalGpu:
    index: int  # NVML / nvidia-smi ordinal
    name: str
    uuid: str  # "GPU-xxxxxxxx-xxxx-xxxx-xxxx-xxxxxxxxxxxx"
    total_bytes: int = 0
    free_bytes: int = 0

    def to_dict(self) -> dict:
        return {
            "index": self.index,
            "name": self.name,
            "uuid": self.uuid,
            "total_gib": round(self.total_bytes / GIB, 2),
            "free_gib": round(self.free_bytes / GIB, 2),
        }


def _text(value) -> str:
    return value.decode(errors="replace") if isinstance(value, bytes) else str(value)


def normalize_uuid(value: str | None) -> str:
    """Lower-case UUID without the ``GPU-`` prefix (torch reports it bare, NVML with the prefix)."""
    text = _text(value or "").strip().lower()
    return text[4:] if text.startswith("gpu-") else text


def same_uuid(a: str | None, b: str | None) -> bool:
    a, b = normalize_uuid(a), normalize_uuid(b)
    return bool(a) and a == b


def list_gpus() -> list[PhysicalGpu]:
    """Every NVIDIA card in the machine, in NVML order. Empty when NVML is unavailable.

    NVML ignores ``CUDA_VISIBLE_DEVICES``, so the list is complete even inside a process
    that was restricted to one card.
    """
    try:
        import pynvml

        pynvml.nvmlInit()
    except Exception:  # noqa: BLE001 - optional dependency / no NVIDIA driver
        return []
    gpus: list[PhysicalGpu] = []
    try:
        for index in range(int(pynvml.nvmlDeviceGetCount())):
            try:
                handle = pynvml.nvmlDeviceGetHandleByIndex(index)
                memory = pynvml.nvmlDeviceGetMemoryInfo(handle)
                gpus.append(
                    PhysicalGpu(
                        index=index,
                        name=_text(pynvml.nvmlDeviceGetName(handle)),
                        uuid=_text(pynvml.nvmlDeviceGetUUID(handle)),
                        total_bytes=int(memory.total),
                        free_bytes=int(memory.free),
                    )
                )
            except Exception as error:  # noqa: BLE001 - a card that fell off the bus must not hide the others
                log.warning("NVML could not read GPU %d: %s", index, error)
    except Exception as error:  # noqa: BLE001
        log.warning("NVML enumeration failed: %s", error)
    finally:
        try:
            pynvml.nvmlShutdown()
        except Exception:  # noqa: BLE001
            pass
    return gpus


def resolve(spec: str | int | None, gpus: list[PhysicalGpu]) -> PhysicalGpu | None:
    """The card ``spec`` names: an NVML index ("1"), a UUID or a unique UUID prefix. None if it matches nothing."""
    text = _text(spec if spec is not None else "").strip()
    if not text or text.lower() == "auto":
        return None
    if text.isdigit():
        index = int(text)
        return next((gpu for gpu in gpus if gpu.index == index), None)
    wanted = normalize_uuid(text)
    matches = [gpu for gpu in gpus if normalize_uuid(gpu.uuid).startswith(wanted)]
    return matches[0] if len(matches) == 1 else None


def apply_selection(spec: str | int | None, environ: dict | None = None, gpus: list[PhysicalGpu] | None = None) -> tuple[PhysicalGpu | None, str | None]:
    """Restrict this process to the selected card. Call before CUDA is initialised.

    Returns ``(card, warning)``. Without a selection the environment is left alone, so a
    ``CUDA_VISIBLE_DEVICES`` set by the user keeps working. A selection that matches no
    card is ignored with a warning instead of leaving the engine without any GPU.
    """
    environ = os.environ if environ is None else environ
    text = _text(spec if spec is not None else "").strip()
    if not text or text.lower() == "auto":
        return None, None
    gpus = list_gpus() if gpus is None else gpus
    if not gpus:
        return None, f"GPU selection {text!r} ignored: NVML reports no NVIDIA GPU."
    chosen = resolve(text, gpus)
    if chosen is None:
        available = ", ".join(f"{gpu.index}: {gpu.name}" for gpu in gpus)
        return None, f"GPU {text!r} was not found (available: {available}); using the default GPU."
    environ[VISIBLE_ENV] = chosen.uuid if chosen.uuid.lower().startswith("gpu-") else f"GPU-{chosen.uuid}"
    return chosen, None


__all__ = ["PhysicalGpu", "SELECTION_ENV", "VISIBLE_ENV", "apply_selection", "list_gpus", "normalize_uuid", "resolve", "same_uuid"]
