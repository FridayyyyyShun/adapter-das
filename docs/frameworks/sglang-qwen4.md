# Qwen4 fused QK on HCU

Qwen4-Exp on SGLang v0.5.22 uses `fused_qk_rmsnorm_rope_gate`. Its PDL decision relies on the numerical CUDA capability returned by Torch. On HIP devices such as gfx938 that reports a CUDA-compatible capability, but the DTK Triton backend cannot lower the CUDA programmatic dependent launch operation.

The SGLang vendor bridge installs a HIP-only guard before the Qwen4 fused QK path runs. The guard clears the module's PDL scheduling bit and retains the same QKV/RMSNorm/RoPE/gate implementation. CUDA is unaffected; no SGLang source or model weight is changed. Import/presence failures are handled by the adapter's startup guard, not by substituting a numerical result.

The companion plugin owns checkpoint normalization, parser registration, QSA MTP windows, and optional operator routes. The maintained launch and GSM8K reproduction instructions are in the companion plugin's `examples/qwen4` directory. Adapter-only tests cover the HIP/CUDA gating; the model-level evidence belongs to the tested pair of commits and configuration, not to the adapter alone.
