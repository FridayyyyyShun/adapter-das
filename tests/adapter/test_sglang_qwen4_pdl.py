import sys
from types import ModuleType, SimpleNamespace
from unittest.mock import patch

from hcu_adapter.infra.triton_pdl import disable_sglang_qk_pdl

MODULE = "sglang.kernels.ops.attention.fused_qk_rmsnorm_rope_gate"


def test_hip_fused_qk_pdl_hint_is_disabled_idempotently():
    qk = ModuleType(MODULE)
    qk._ENABLE_PDL = True
    qk.fused_qk_rmsnorm_rope_gate = object()
    original = qk.fused_qk_rmsnorm_rope_gate
    with patch.dict(sys.modules, {"torch": SimpleNamespace(version=SimpleNamespace(hip="7.2")), MODULE: qk}):
        disable_sglang_qk_pdl()
        disable_sglang_qk_pdl()
        assert qk._ENABLE_PDL is False
        assert qk.fused_qk_rmsnorm_rope_gate is original


def test_cuda_fused_qk_pdl_hint_is_left_on():
    qk = ModuleType(MODULE)
    qk._ENABLE_PDL = True
    with patch.dict(sys.modules, {"torch": SimpleNamespace(version=SimpleNamespace(hip=None)), MODULE: qk}):
        disable_sglang_qk_pdl()
        assert qk._ENABLE_PDL is True
