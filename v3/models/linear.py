"""Linear substitutes of single parts (V3 handbook 12, "Contribution audit per module"): the same inputs, outputs, start and place in the training, but
nothing inside bends. What a part gains over its substitute is what its nonlinearity is worth; what the substitute gains over leaving the part out
is what its inputs are worth.

The bounds that keep a law proper stay: a rate is still the softplus of what its network says, and a coupling still limits its log scale."""
from torch import nn

BENT = (nn.SiLU, nn.GELU, nn.Dropout, nn.LayerNorm)


class Cell(nn.Module):
    """new state = W x + U h + b in place of a gated cell; half of the old state stays at the start."""

    def __init__(self, inputs, width):
        super().__init__()
        self.new, self.old = nn.Linear(inputs, width), nn.Linear(width, width, bias=False)
        nn.init.xavier_uniform_(self.new.weight), nn.init.zeros_(self.new.bias), nn.init.eye_(self.old.weight)
        self.old.weight.data.mul_(0.5)

    def forward(self, x, h):
        return self.new(x) + self.old(h)


def straight(part):
    """The part itself, changed in place. Attention keeps its admissible edges and its learned bias, and no longer looks at the content."""
    for m in list(part.modules()):
        if hasattr(m, "static"):
            m.static = True
        if hasattr(m, "even"):
            m.even = True
        for name, child in list(m.named_children()):
            if isinstance(child, BENT):
                setattr(m, name, nn.Identity())
            elif isinstance(child, nn.GRUCell):
                setattr(m, name, Cell(child.input_size, child.hidden_size))
    return part


def kind(given, full):
    """(kind of the part to build, what to do with it) of a setting that may say "linear"."""
    return (full, straight) if given == "linear" else (given, lambda part: part)
