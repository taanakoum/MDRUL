"""Encoders whose last blocks may learn (V3 handbook 4): E0 frozen cache, E1 layer mixture with low-rank updates, E2 also opens the
last blocks. Everything up to the third block from the end never changes and is cached; what follows is recomputed at every use, so
no detached feature sits on the path of a trained weight."""
import math

import torch
from torch import nn
from torch.nn import functional as F

RANKS = {"default": dict(force=8, image=8, text=4), "high": dict(force=16, image=8, text=8)}
DEPTHS = 4   # hidden blocks that are mixed
TRAINED = 2  # blocks that carry the updates


class LowRank(nn.Module):
    """W' = W + (alpha / r) B A on named row slices of a frozen linear map; B starts at zero, so the start is the original map."""

    def __init__(self, base, rank, rows=None, dropout=0.05):
        super().__init__()
        self.base = base.requires_grad_(False)
        self.rows = {"all": (0, base.out_features)} if rows is None else dict(rows)
        self.scale = 2.0  # alpha = 2 r
        self.drop = nn.Dropout(dropout)
        self.a, self.b = nn.ParameterDict(), nn.ParameterDict()
        for name, (lo, hi) in self.rows.items():
            if not 0 <= lo < hi <= base.out_features:
                raise ValueError(f"rows {name} outside the map")
            a = torch.empty(rank, base.in_features)
            nn.init.kaiming_uniform_(a, a=math.sqrt(5))
            self.a[name], self.b[name] = nn.Parameter(a), nn.Parameter(torch.zeros(hi - lo, rank))

    def forward(self, x):
        out, y = self.base(x), self.drop(x)
        add = torch.zeros_like(out)
        for name, (lo, hi) in self.rows.items():
            add[..., lo:hi] = self.scale * F.linear(F.linear(y, self.a[name]), self.b[name])
        return out + add


class LayerMix(nn.Module):
    """Softmax weights over depths from masked means: a_l = w^T tanh(W v_l + b_l)."""

    def __init__(self, width, learned=True):
        super().__init__()
        self.learned = learned
        if learned:
            self.enter, self.depth, self.w = nn.Linear(width, 32, bias=False), nn.Parameter(torch.zeros(DEPTHS, 32)), nn.Parameter(torch.randn(32) * 0.02)
            nn.init.xavier_uniform_(self.enter.weight)

    def forward(self, x, mask):
        """x [R, 4, T, d], mask [R, T] -> tokens [R, T, d] and weights [R, 4]."""
        if not self.learned:
            return x[:, -1], x.new_tensor([0.0, 0.0, 0.0, 1.0]).expand(len(x), DEPTHS)
        m = mask[:, None, :, None].to(x.dtype)
        mean = (x * m).sum(2) / m.sum(2).clamp_min(1)
        a = torch.softmax(torch.tanh(self.enter(mean) + self.depth) @ self.w, -1)
        return (a[..., None, None] * x).sum(1), a


class Tail(nn.Module):
    """The last two blocks of one backbone. `names` lists what was changed, for the run manifest."""

    def __init__(self, blocks, rank, adapt):
        super().__init__()
        self.blocks, self.adapt, self.names = nn.ModuleList(blocks).requires_grad_(False), adapt, []
        if adapt:
            for i, block in enumerate(self.blocks):
                self.names += self.install(i, block, rank)

    def install(self, i, block, rank):
        raise NotImplementedError

    def low_rank(self):
        return [p for n, p in self.named_parameters() if ".a." in n or ".b." in n]

    def original(self, last=1):
        """Weights of the last `last` blocks without the updates (stage E2)."""
        return [p for block in list(self.blocks)[len(self.blocks) - last:] for n, p in block.named_parameters() if ".a." not in n and ".b." not in n]

    def open(self, last):
        for p in self.original(last):
            p.requires_grad_(True)
        return self

    def train(self, mode=True):
        """The backbone's own dropout stays off; only the input dropout of the updates follows the mode."""
        super().train(False)
        self.training = mode
        for m in self.modules():
            if isinstance(m, LowRank):
                m.drop.train(mode)
        return self


def last_blocks(blocks, count=DEPTHS):
    if len(blocks) < count:
        raise ValueError(f"the backbone has {len(blocks)} blocks, {count} are requested")
    return list(range(len(blocks) - count, len(blocks)))


class ForceTail(Tail):
    """Mantis: fused query-key-value map; each 512-sample chunk is described by its first token."""

    width = 256

    def __init__(self, backbone, rank=8, adapt=True):
        layers = backbone.vit_unit.transformer.layers if hasattr(backbone, "vit_unit") else backbone.transf_unit.transformer.layers
        self.ids = last_blocks(layers)
        super().__init__([layers[i] for i in self.ids[-TRAINED:]], rank, adapt)

    def install(self, i, block, rank):
        att = block[0].fn
        third = att.to_qkv.out_features // 3
        att.to_qkv = LowRank(att.to_qkv, rank, dict(q=(0, third), v=(2 * third, 3 * third)))
        return [f"layers.{self.ids[-TRAINED + i]}.0.fn.to_qkv[{n}]" for n in ("q", "v")]

    @staticmethod
    @torch.no_grad()
    def prefix(backbone, values):
        """values [n, 1, 512] -> first tokens after the two blocks before the trained ones [n, 2, d], sequence [n, 33, d]."""
        unit = backbone.vit_unit if hasattr(backbone, "vit_unit") else backbone.transf_unit
        x = backbone.tokgen_unit(values)
        x = torch.cat((unit.cls_token.expand(len(x), 1, -1), x), 1)
        x = unit.pos_encoder(x.transpose(0, 1)).transpose(0, 1)
        first, layers = [], unit.transformer.layers
        for att, ff in list(layers)[: len(layers) - TRAINED]:
            x = att(x) + x
            x = ff(x) + x
            first.append(x[:, 0])
        return torch.stack(first[-(DEPTHS - TRAINED):], 1), x

    def forward(self, first, x, place, count):
        """place [n]: recording * 12 + axis * 4 + time bin of every chunk; count: number of recordings.
        Returns [R, 4, 12, d] means of the chunks in every cell and their mask [R, 12]."""
        rows = list(first.unbind(1))
        for att, ff in self.blocks:
            x = att(x) + x
            x = ff(x) + x
            rows.append(x[:, 0])
        rows = torch.stack(rows, 1)
        total = rows.new_zeros(12 * count, *rows.shape[1:]).index_add(0, place, rows)
        n = torch.zeros(12 * count, dtype=rows.dtype).index_add(0, place, torch.ones(len(place), dtype=rows.dtype))
        return (total / n.clamp_min(1)[:, None, None]).unflatten(0, (count, 12)).transpose(1, 2), n.view(count, 12) > 0


class ImageTail(Tail):
    """DINOv2: separate query and value maps; the class token and eight regions of the 16 x 16 grid, after the final norm."""

    width = 384

    def __init__(self, backbone, rank=8, adapt=True):
        self.ids = last_blocks(backbone.encoder.layer)
        super().__init__([backbone.encoder.layer[i] for i in self.ids[-TRAINED:]], rank, adapt)
        self.norm = backbone.layernorm.requires_grad_(False)

    def install(self, i, block, rank):
        for n in ("q_proj", "v_proj"):
            setattr(block.attention, n, LowRank(getattr(block.attention, n), rank))
        return [f"encoder.layer.{self.ids[-TRAINED + i]}.attention.{n}" for n in ("q_proj", "v_proj")]

    @staticmethod
    @torch.no_grad()
    def prefix(backbone, pixels):
        """-> pooled tokens after the two blocks before the trained ones [n, 2, 9, d], sequence [n, 257, d]."""
        from wp04.encoders import spatial_pool

        x, rows = backbone.embeddings(pixels), []
        layers = backbone.encoder.layer
        for block in list(layers)[: len(layers) - TRAINED]:
            x = block(x)
            rows.append(x)
        return torch.stack([spatial_pool(backbone.layernorm(r)) for r in rows[-(DEPTHS - TRAINED):]], 1), x

    def forward(self, pooled, x):
        from wp04.encoders import spatial_pool

        rows = list(pooled.unbind(1))
        for block in self.blocks:
            x = block(x)
            rows.append(spatial_pool(self.norm(x)))
        return torch.stack(rows, 1), torch.ones(len(x), 9, dtype=torch.bool)


class TextTail(Tail):
    """Qwen3: the last real token of a clause. Its blocks may only learn from texts that are independent of the other sources."""

    width = 1024

    def __init__(self, backbone, rank=4, adapt=True, independent=0):
        if adapt and not independent:
            raise ValueError("a text backbone is never trained without independent admissible text")
        self.ids = last_blocks(backbone.layers)
        super().__init__([backbone.layers[i] for i in self.ids[-TRAINED:]], rank, adapt)
        self.norm, self.rotary = backbone.norm.requires_grad_(False), backbone.rotary_emb

    def install(self, i, block, rank):
        for n in ("q_proj", "v_proj"):
            setattr(block.self_attn, n, LowRank(getattr(block.self_attn, n), rank))
        return [f"layers.{self.ids[-TRAINED + i]}.self_attn.{n}" for n in ("q_proj", "v_proj")]

    @staticmethod
    def causal(mask, dtype):
        """Additive mask for left-padded rows: a token sees the real tokens up to itself."""
        n = mask.shape[-1]
        ok = torch.ones(n, n, dtype=torch.bool).tril() & mask.bool()[:, None, :] | torch.eye(n, dtype=torch.bool)
        return torch.zeros(ok.shape, dtype=dtype).masked_fill(~ok, torch.finfo(dtype).min)[:, None]

    @staticmethod
    def positions(mask):
        return torch.arange(mask.shape[-1]).expand_as(mask)

    @classmethod
    @torch.no_grad()
    def prefix(cls, backbone, ids, mask):
        """-> clause vectors after the two blocks before the trained ones [n, 2, d], sequence [n, T, d]."""
        from wp04.encoders import last_valid

        x, rows = backbone.embed_tokens(ids), []
        rope, m = backbone.rotary_emb(x, cls.positions(mask)), cls.causal(mask, x.dtype)
        layers = backbone.layers
        for block in list(layers)[: len(layers) - TRAINED]:
            x = cls.step(block, x, m, rope)
            rows.append(x)
        return torch.cat([last_valid(backbone.norm(r), mask) for r in rows[-(DEPTHS - TRAINED):]], 1), x

    @staticmethod
    def step(block, x, mask, rope):
        out = block(x, attention_mask=mask, position_embeddings=rope)
        return out[0] if isinstance(out, tuple) else out

    def forward(self, pooled, x, mask):
        from wp04.encoders import last_valid

        rows, rope, m = list(pooled.unbind(1)), self.rotary(x, self.positions(mask)), self.causal(mask, x.dtype)
        for block in self.blocks:
            x = self.step(block, x, m, rope)
            rows.append(last_valid(self.norm(x), mask)[:, 0])
        return torch.stack(rows, 1)[:, :, None], torch.ones(len(x), 1, dtype=torch.bool)


class AdaptiveEncoders(nn.Module):
    """level "E0": nothing changes. "E1": learned mixture and low-rank updates. "E2": E1 whose last blocks open during P1.

    store: object with `force(rows)`, `image(rows)`, `text(rows)` that returns the cached prefix of releases (`releases.Store`)."""

    def __init__(self, level="E1", mix=True, families=("force", "image"), ranks="default", backbones=None, independent_text=0):
        super().__init__()
        if level not in ("E0", "E1", "E2"):
            raise ValueError(level)
        self.level, self.families, self.weights = level, tuple(families), {}
        self.rest(False)
        self.tails, self.mixes = nn.ModuleDict(), nn.ModuleDict()
        if level == "E0":
            return
        for kind, cls in dict(force=ForceTail, image=ImageTail).items():
            self.tails[kind] = cls(backbones[kind], RANKS[ranks][kind], kind in families)
        if "text" in families:
            self.tails["text"] = TextTail(backbones["text"], RANKS[ranks]["text"], True, independent_text)
        for kind, width in dict(force=256, image=384, text=1024).items():
            self.mixes[kind] = LayerMix(width, mix)

    def features(self, kind, where, store):
        """Mixed features of the releases named by `where` [...] (rows of the store, -1 for none) -> [..., tokens]; zero for none.
        A release that occurs several times is computed once."""
        on, shape = where >= 0, dict(force=(3, 4, 256), image=(9, 384), text=(1024,))[kind]
        if not on.any():
            return torch.zeros((*where.shape, *shape))
        rows, back = where[on].unique(return_inverse=True)
        if self.resting:
            have = self.memo.setdefault(kind, {})
            todo = [r for r in rows.tolist() if r not in have]
            with torch.no_grad():
                for lo in range(0, len(todo), 32):
                    have.update(zip(todo[lo: lo + 32], self.compute(kind, torch.tensor(todo[lo: lo + 32]), store, shape).unbind(0)))
            x = torch.stack([have[r] for r in rows.tolist()])
        else:
            x = self.compute(kind, rows, store, shape)
        return x.new_zeros((*where.shape, *shape)).index_put((on,), x[back])

    def compute(self, kind, rows, store, shape):
        got = store.get(kind, rows)
        x, mask = self.tails[kind](*got) if kind in self.tails else (got[0][:, :, None], torch.ones(len(rows), 1, dtype=torch.bool))
        x, self.weights[kind] = self.mixes[kind](x, mask)
        return (x * mask[..., None]).reshape(len(rows), *shape)

    def rest(self, on=True):
        """While the encoders rest, every release is computed once. Called again after every change of their weights."""
        self.resting, self.memo = on, {}

    def forward(self, b, store):
        """A batch of streams with every feature recomputed from the cached prefix; gradients reach the trained weights.
        b["release"] [B, L, 12]: rows of the force recording, the photo, four clauses and six status clauses."""
        if self.level == "E0":
            return b
        w = b["release"]
        text = self.features("text", w[..., 2:12], store)
        return dict(b, force_x=self.features("force", w[..., 0], store), image_x=self.features("image", w[..., 1], store),
                    slots=text[..., :4, :], alt_status=text[..., 4:, :])

    def passes(self, x, store):
        """The same for the pass table of pretraining, whose rows also hold a second wording and four relit photos."""
        if self.level == "E0":
            return x
        w = x["release"].masked_fill(~x["valid"][..., None], -1)
        text = self.features("text", w[..., 2:10], store)
        photo = self.features("image", torch.cat((w[..., 1:2], w[..., 18:22]), -1), store)
        return dict(x, force_x=self.features("force", w[..., 0], store), image_x=photo[..., 0, :, :], mild=photo[..., 1:, :, :],
                    slots=text[..., :4, :], words=text[..., 4:, :])

    def groups(self):
        """Parameters by kind: mixture, low-rank updates, original weights that E2 has opened."""
        opened = [p for t in self.tails.values() for p in t.original(TRAINED) if p.requires_grad]
        return dict(mix=list(self.mixes.parameters()), low_rank=[p for t in self.tails.values() for p in t.low_rank()], opened=opened)

    def open(self, last):
        if self.level != "E2":
            raise ValueError("only E2 opens original weights")
        for t in self.tails.values():
            if t.adapt:
                t.open(last)

    def names(self):
        return {k: t.names for k, t in self.tails.items()}


@torch.no_grad()
def text_depths(backbone, tokenizer, texts):
    """[n, 4, d]: the last real token of every text at the four mixed depths of a frozen text backbone, after the final norm."""
    from wp04.encoders import last_valid

    t = tokenizer(texts, truncation=True, max_length=256, padding=True, padding_side="left", return_tensors="pt")
    pooled, x = TextTail.prefix(backbone, t["input_ids"], t["attention_mask"])
    rope, m, rows = backbone.rotary_emb(x, TextTail.positions(t["attention_mask"])), TextTail.causal(t["attention_mask"], x.dtype), [pooled]
    for block in list(backbone.layers)[-TRAINED:]:
        x = TextTail.step(block, x, m, rope)
        rows.append(last_valid(backbone.norm(x), t["attention_mask"]))
    return torch.cat(rows, 1)
