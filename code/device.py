"""Pick the compute device: Apple-silicon GPU (MPS), CUDA, or CPU.

FNOs rely on complex FFTs and complex einsum. MPS support for these has changed between PyTorch
releases, so "auto" runs a small spectral-layer forward + backward on the candidate device and
compares it with the CPU result. If anything fails or disagrees, it falls back to CPU.
"""
import os
import torch

os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")   # unsupported MPS ops run on CPU instead of crashing


def _spectral_selftest(dev):
    from fno import SpectralConv2d
    from fno3d import SpectralConv3d
    torch.manual_seed(0)
    for layer, shape in [(SpectralConv2d(4, 4, 6, 8), (2, 4, 32, 64)), (SpectralConv3d(4, 4, 4, 6, 4), (1, 4, 16, 32, 24))]:
        x = torch.randn(*shape)
        y_cpu = layer(x); y_cpu.sum().backward()
        g_cpu = [p.grad.clone() for p in layer.parameters()]
        layer.zero_grad()
        ld = layer.to(dev); xd = x.to(dev).requires_grad_(False)
        y_dev = ld(xd); y_dev.sum().backward()
        if not torch.allclose(y_dev.cpu(), y_cpu, atol=1e-4, rtol=1e-3):
            raise RuntimeError("forward mismatch")
        for g, p in zip(g_cpu, ld.parameters()):
            if not torch.allclose(p.grad.cpu(), g, atol=1e-3, rtol=1e-2):
                raise RuntimeError("gradient mismatch")
        layer.to("cpu")


def pick_device(choice="auto", verbose=True):
    if choice != "auto":
        dev = torch.device(choice)
    elif torch.cuda.is_available():
        dev = torch.device("cuda")
    elif torch.backends.mps.is_available():
        try:
            _spectral_selftest(torch.device("mps"))
            dev = torch.device("mps")
        except Exception as e:                       # noqa: BLE001
            if verbose:
                print(f"[device] MPS self-test failed ({type(e).__name__}: {e}); using CPU")
            dev = torch.device("cpu")
    else:
        dev = torch.device("cpu")
    if dev.type == "cpu":
        torch.set_num_threads(max(1, os.cpu_count() or 1))
    if verbose:
        print(f"[device] using {dev} (torch {torch.__version__}, cpu threads {torch.get_num_threads()})")
    return dev


def cpu_state(model):
    """State dict on CPU, so checkpoints load anywhere."""
    return {k: v.detach().cpu() for k, v in model.state_dict().items()}
