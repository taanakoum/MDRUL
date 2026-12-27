"""A graphics card that does not exist. Every tensor stays in ordinary memory but carries a mark that says where it would live; an operation
that would meet tensors of both places raises, as the real card would. Numbers are those of the processor, so a run on the pretended card
must give the numbers of a run without it.

Allowed, as on a real card: numbers without dimensions from anywhere, an index from the processor into a tensor of the card, and copies."""
import contextlib

import torch
import torch.nn.utils.clip_grad
import torch.utils._foreach_utils
from torch.overrides import TorchFunctionMode

from v3 import device

CARD = torch.device("meta", 0)   # a name that torch can parse (the number keeps `get_default_device` from asking a new tensor); nothing is ever made there
MAKES = {torch.zeros, torch.ones, torch.full, torch.empty, torch.arange, torch.linspace, torch.logspace, torch.eye, torch.tensor, torch.as_tensor, torch.rand, torch.randn, torch.randint, torch.randperm,
         torch.scalar_tensor, torch.hann_window, torch.tril_indices, torch.triu_indices, torch.normal, torch.asarray}
CROSSES = {"copy_", "to", "cpu", "__set__", "__get__", "load_state_dict", "__deepcopy__", "__repr__", "__format__", "type",
           "_has_compatible_shallow_copy_type"}


class Mixed(RuntimeError):
    """Expected all tensors to be on the same device."""


def marked(x):
    return getattr(x, "_card", False)


def mark(x, on=True):
    if isinstance(x, torch.Tensor):
        if on:
            x._card = True
        elif marked(x):
            del x._card            # nothing of this file may end up in a stored result
    elif isinstance(x, (list, tuple)):
        for v in x:
            mark(v, on)
    elif isinstance(x, dict):
        for v in x.values():
            mark(v, on)
    return x


def tensors(x):
    if isinstance(x, torch.Tensor):
        yield x
    elif isinstance(x, (list, tuple)):
        for v in x:
            yield from tensors(v)
    elif isinstance(x, dict):
        for v in x.values():
            yield from tensors(v)


class Watch(TorchFunctionMode):
    count = 0

    def __torch_function__(self, func, types, args=(), kwargs=None):
        kwargs, name = dict(kwargs or {}), getattr(func, "__name__", str(func))
        Watch.count += 1
        where = kwargs.get("device")
        if func == torch.Tensor.device.__get__:
            return CARD if marked(args[0]) else torch.device("cpu")
        if func in MAKES or name in ("new_zeros", "new_ones", "new_full", "new_empty", "new_tensor"):
            card = torch.device(where) == CARD if where is not None else marked(args[0]) if name.startswith("new_") else torch.get_default_device() == CARD
            if func in (torch.as_tensor, torch.asarray) and isinstance(args[0], torch.Tensor) and where is None:
                card = marked(args[0])                                        # torch leaves a tensor where it is
            kwargs["device"] = "cpu"
            return mark(func(*args, **kwargs), card)
        every = list(tensors((args, kwargs)))
        if name == "to":
            target = next((v for v in (*args[1:], where) if isinstance(v, (torch.device, str, torch.Tensor)) and not (isinstance(v, str) and v in ("f",))), None)
            kwargs.pop("device", None)
            rest = [v for v in args[1:] if isinstance(v, torch.dtype)]
            out = func(args[0], *rest, **kwargs) if rest or kwargs else args[0]
            if target is None:
                return mark(out, marked(args[0]))
            card = marked(target) if isinstance(target, torch.Tensor) else torch.device(target) == CARD
            return mark(out, card) if card == marked(args[0]) or out is not args[0] else mark(out.detach().clone().requires_grad_(out.requires_grad) if out.is_leaf else out.clone(), card)
        if name == "cpu":
            return mark(args[0].clone(), False)
        if name in ("__array__", "numpy") and marked(args[0]):
            raise Mixed("numpy cannot read the memory of a card")
        if name == "__set__":
            out = func(*args, **kwargs)
            if isinstance(args[1], torch.Tensor):
                mark(args[0], marked(args[1]))
            return out
        if name not in CROSSES:
            big = [t for t in every if t.dim()]
            if name in ("__getitem__", "__setitem__", "index_put", "index_put_") and not all(marked(t) == marked(args[0]) for t in big):
                if not marked(args[0]):
                    raise Mixed(f"{name}: a tensor of the processor and an index or a value of the card")
                if name != "__getitem__" and isinstance(args[-1], torch.Tensor) and args[-1].dim() and not marked(args[-1]):
                    raise Mixed(f"{name}: a value of the processor for a tensor of the card")
            elif len({marked(t) for t in big}) > 1:
                raise Mixed(f"{name}: " + ", ".join(f"{'card' if marked(t) else 'processor'}{tuple(t.shape)}" for t in big))
        out = func(*args, **kwargs)
        card = any(marked(t) for t in every) if name != "copy_" else marked(args[0])
        if any(isinstance(t, torch.Tensor) for t in tensors(out)):
            for t in tensors(out):
                if not (args and t is args[0] and name.endswith("_") and not name.endswith("__")):
                    mark(t, card)
        return out


@contextlib.contextmanager
def card():
    """Inside, `v3.device` believes in a card."""
    numpy_ = device.ORIGINAL["numpy"]
    rng, new = (torch.cuda.get_rng_state, torch.cuda.set_rng_state), torch.nn.Parameter.__new__
    many = [m for m in (torch.nn.utils.clip_grad, torch.utils._foreach_utils) if hasattr(m, "_device_has_foreach_support")]
    grouped = [m._device_has_foreach_support for m in many]
    for m in many:                                         # gradients are clipped in one sum on the processor and on a real card
        m._device_has_foreach_support = lambda _: True
    torch.nn.Parameter.__new__ = lambda cls, data=None, requires_grad=True: mark(new(cls, data, requires_grad), data is not None and marked(data))
    torch.cuda.get_rng_state, torch.cuda.set_rng_state = torch.get_rng_state, lambda s: None
    watch = Watch()
    try:
        with watch:
            torch.set_default_device(CARD)
            device.install(lambda t: mark(t, torch.get_default_device() == CARD), lambda device=None: watch_off(device_generator), lambda devices=None, **k: device.ORIGINAL["fork"](devices=[], **k))
            torch.Tensor.numpy = lambda self, *a, **k: free(numpy_, self.detach(), *a, **k)
            device.STATE.update(kind="cuda", name="cuda/pretended")
            yield watch
    finally:
        device.restore()
        torch.nn.Parameter.__new__ = new
        for m, f in zip(many, grouped):
            m._device_has_foreach_support = f
        torch.cuda.get_rng_state, torch.cuda.set_rng_state = rng


def device_generator():
    return device.ORIGINAL["generator"]()


def watch_off(f):
    return f()


def free(f, *a, **k):
    with torch._C.DisableTorchFunction():
        return f(*a, **k)
