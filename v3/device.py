"""Where a process computes: the processor, or one graphics card.

The audited V2.1 code names no device, and its files must not change (their hash names stored results). So a program that wants the card
calls `use("cuda")` before anything else: new tensors are then made there, arrays that come from numpy are moved there, and results are
moved back when numpy asks for them. Random streams are drawn on the card and are restored after a fork, as on the processor. Numbers from
two kinds of device are never compared with each other: the kind is part of the name of every stored result (`v3.training.keys`)."""
import os

import torch

ORIGINAL = dict(from_numpy=torch.from_numpy, numpy=torch.Tensor.numpy, generator=torch.Generator, fork=torch.random.fork_rng)
STATE = dict(kind="cpu", name="cpu")


def name():
    """Kind and model, for example "cpu" or "cuda/Tesla V100-PCIE-32GB"."""
    return STATE["name"]


def kind():
    return STATE["kind"]


def tag():
    """The part of the name that decides which results may be compared: "cpu", "v100", "a100", or the full name of another card."""
    n = STATE["name"].lower()
    return "cpu" if STATE["kind"] == "cpu" else next((t for t in ("v100", "a100") if t in n), n)


def peak_mb(start=False):
    """The most memory of the card that this process has held since the last start, in MB; 0 on processors."""
    if STATE["kind"] == "cpu" or not torch.cuda.is_initialized():
        return 0
    if start:
        torch.cuda.reset_peak_memory_stats()
    return round(torch.cuda.max_memory_allocated() / 2**20)


def batch(cpu, card):
    """How many streams go through the network at once where no gradient is needed. A card is kept busy only by large batches."""
    return cpu if STATE["kind"] == "cpu" else card


def as_class(make):
    """`torch.Generator` that makes its streams with `make`. It stays a class: parts of torch that are imported later write
    `torch.Generator | None` or ask whether something is one."""
    old = ORIGINAL["generator"]

    class Kind(type(old)):
        def __instancecheck__(cls, x):
            return isinstance(x, old)

    class Generator(old, metaclass=Kind):
        def __new__(cls, device=None):
            return make(device)
    return Generator


def install(place, generator, fork):
    """Puts the three meeting points of numpy, random streams and tensors on the chosen device. Tests call it with their own functions."""
    torch.from_numpy = lambda x: place(ORIGINAL["from_numpy"](x))
    torch.Tensor.numpy = lambda self, *a, **k: ORIGINAL["numpy"](self.detach().cpu() if self.is_cuda else self, *a, **k)
    torch.Generator = as_class(generator)
    torch.random.fork_rng = fork


def restore():
    torch.from_numpy, torch.Tensor.numpy = ORIGINAL["from_numpy"], ORIGINAL["numpy"]
    torch.Generator, torch.random.fork_rng = ORIGINAL["generator"], ORIGINAL["fork"]
    torch.set_default_device(None)
    STATE.update(kind="cpu", name="cpu")


def use(what=None, threads=1):
    """what: "cpu", "cuda" or None for the environment variable P14_DEVICE. Returns `name()`."""
    what = what or os.environ.get("P14_DEVICE", "cpu")
    if what not in ("cpu", "cuda"):
        raise ValueError(what)
    torch.set_num_threads(threads)
    if what == "cpu":
        return name()
    if not torch.cuda.is_available():
        raise RuntimeError("BAD GPU NODE: no graphics card can be used here")
    if not os.environ.get("CUBLAS_WORKSPACE_CONFIG"):
        raise RuntimeError("set CUBLAS_WORKSPACE_CONFIG=:4096:8 before the program starts, or products of matrices are not repeatable")
    card = torch.device("cuda", torch.cuda.current_device())
    torch.ones(8, device=card).sum().item()   # a card that is present but broken fails here, not after an hour
    torch.backends.cudnn.benchmark, torch.backends.cudnn.deterministic = False, True
    torch.backends.cuda.matmul.allow_tf32 = torch.backends.cudnn.allow_tf32 = False  # an A100 would otherwise round more coarsely than a V100
    torch.set_default_device(card)
    # inside `with torch.device("cpu")` everything stays on the processor
    install(lambda t: t.to(torch.get_default_device()), lambda device=None: ORIGINAL["generator"](device=device or torch.get_default_device()),
            lambda devices=None, **k: ORIGINAL["fork"](devices=[card.index], **k))
    STATE.update(kind="cuda", name=f"cuda/{torch.cuda.get_device_name(card)}")
    return name()


def on_cpu(x):
    """The same nested object with every tensor on the processor: stored results can be read anywhere."""
    if torch.is_tensor(x):
        return x.cpu()
    if isinstance(x, dict):
        return type(x)((k, on_cpu(v)) for k, v in x.items())
    if isinstance(x, (list, tuple)):
        return type(x)(on_cpu(v) for v in x)
    return x


def here(x):
    """The same nested object with every tensor where this process computes."""
    if kind() == "cpu":
        return x
    if torch.is_tensor(x):
        return x.to(torch.get_default_device())
    if isinstance(x, dict):
        return type(x)((k, here(v)) for k, v in x.items())
    if isinstance(x, (list, tuple)):
        return type(x)(here(v) for v in x)
    return x


def random_state():
    """States of the streams a stage draws from."""
    return dict(cpu=torch.get_rng_state(), card=torch.cuda.get_rng_state() if kind() == "cuda" else None)


def set_random_state(s):
    if not isinstance(s, dict):
        s = dict(cpu=s, card=None)
    torch.set_rng_state(s["cpu"].cpu())
    if kind() == "cuda" and s["card"] is not None:
        torch.cuda.set_rng_state(s["card"].cpu())
