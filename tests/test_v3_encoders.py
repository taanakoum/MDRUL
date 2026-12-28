"""Adaptive encoders of V3: the untouched start equals the frozen cache, and only the named weights learn (acceptance row 1)."""
import copy
import unittest
from functools import lru_cache

import numpy as np
import torch
from torch import nn

import data.source  # noqa: F401
from v3.encoders import adaptive, releases


@lru_cache
def backbone(kind):
    from data.features import encoder

    return encoder(kind)


class Update(unittest.TestCase):
    def test_named_rows_only(self):
        torch.manual_seed(0)
        base = nn.Linear(10, 12, bias=False)
        m, x = adaptive.LowRank(copy.deepcopy(base), 2, dict(q=(0, 4), v=(8, 12))).eval(), torch.randn(5, 10)
        self.assertTrue(torch.equal(m(x), base(x)))
        nn.init.normal_(m.b["v"])
        d = m(x) - base(x)
        self.assertEqual(float(d[:, :8].abs().max()), 0.0)
        torch.testing.assert_close(d[:, 8:], 2 * x @ m.a["v"].T @ m.b["v"].T, atol=1e-5, rtol=0)
        m(x).square().sum().backward()
        self.assertIsNone(m.base.weight.grad)
        self.assertGreater(float(m.b["q"].grad.abs().sum()), 0)

    def test_mixture(self):
        mix = adaptive.LayerMix(8)
        x, mask = torch.randn(3, 4, 5, 8), torch.tensor([[1, 1, 0, 0, 1]] * 3).bool()
        out, a = mix(x, mask)
        torch.testing.assert_close(a.sum(-1), torch.ones(3))
        y = x.clone()
        y[:, :, 2:4] = 1e3
        self.assertTrue(torch.equal(a, mix(y, mask)[1]))  # hidden tokens do not steer the weights
        self.assertTrue(torch.equal(adaptive.LayerMix(8, learned=False)(x, mask)[0], x[:, -1]))

    def test_missing_layers_are_an_error(self):
        with self.assertRaises(ValueError):
            adaptive.last_blocks(range(3))


class Force(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from wp04.encoders import force_chunks, force_tokens

        torch.manual_seed(0)
        encode, rng = backbone("force"), np.random.default_rng(0)
        waves = [np.cumsum(rng.normal(0, 1, (n, 3)), 0) for n in (8192, 3000)]
        waves[0][:, 1] = np.nan  # a lost axis
        chunks = [force_chunks(x, np.arange(len(x)) / 1000, 1000.0, len(x)) for x in waves]
        cls.want = [force_tokens(encode, c) for c in chunks]
        rows = [releases.force_rows(encode.backbone, c) for c in chunks]
        cls.inputs = releases.assemble("force", {k: torch.from_numpy(np.concatenate([r[k] for r in rows])) for k in rows[0]})
        cls.tail = adaptive.ForceTail(copy.deepcopy(encode.backbone))

    def test_start_is_the_frozen_cache(self):
        x, mask = self.tail.eval()(*self.inputs)
        self.assertEqual(x.shape, (2, 4, 12, 256))
        for r, (tokens, count) in enumerate(self.want):
            self.assertTrue(torch.equal(mask[r], count.flatten() > 0))
            torch.testing.assert_close(x[r, -1], tokens.flatten(0, 1), atol=1e-5, rtol=0)
        self.assertEqual(self.tail.names, [f"layers.{i}.0.fn.to_qkv[{n}]" for i in (4, 5) for n in "qv"])

    def test_who_learns(self):
        tail = copy.deepcopy(self.tail).train()
        torch.manual_seed(1)
        tail(*self.inputs)[0][:, -1].square().sum().backward()
        trained = {n for n, p in tail.named_parameters() if p.grad is not None and p.grad.any()}
        self.assertTrue(trained and all(".b." in n for n in trained))  # A follows once B has left zero
        before = tail.eval()(*self.inputs)[0]
        with torch.no_grad():
            for p in tail.low_rank():
                p += 0.01
        after = tail(*self.inputs)[0]
        self.assertTrue(torch.equal(before[:, :2], after[:, :2]))   # the cached depths
        self.assertFalse(torch.allclose(before[:, 2], after[:, 2]))
        self.assertFalse(any(p.requires_grad for p in tail.original(2)))
        tail.open(1)
        self.assertTrue(all(p.requires_grad for p in tail.original(1)))
        self.assertEqual(sum(p.requires_grad for p in tail.original(2)), len(tail.original(1)))


class Image(unittest.TestCase):
    def test_start_is_the_frozen_cache(self):
        from PIL import Image as Picture
        from wp04.encoders import image_tokens, image_transform

        encode, rng = backbone("image"), np.random.default_rng(0)
        pixels = torch.stack([image_transform(Picture.fromarray(rng.integers(0, 255, (300, 320, 3), np.uint8)))[0] for _ in range(2)])
        want = image_tokens(encode, pixels)
        tail = adaptive.ImageTail(copy.deepcopy(encode.backbone)).eval()
        inputs = adaptive.ImageTail.prefix(encode.backbone, pixels)
        x, mask = tail(*inputs)
        self.assertEqual((x.shape, bool(mask.all())), ((2, 4, 9, 384), True))
        torch.testing.assert_close(x[:, -1], want, atol=2e-5, rtol=0)
        x[:, -1].square().sum().backward()
        self.assertEqual({n.split(".")[-2] for n, p in tail.named_parameters() if p.grad is not None and p.grad.any()}, {"b"})
        self.assertEqual(tail.names[0], "encoder.layer.10.attention.q_proj")


class Released(unittest.TestCase):
    """The real files of the main dataset, inputs only."""

    def test_every_capture_and_sentence_of_a_real_stream_is_found(self):
        """Sentences are copied into a report, so an address does not find them: with it, every arm that trains encoders stopped at its first report."""
        from data.batch import fit_assets
        from data.features import folder, series
        from v21.data import clauses, events, streams
        from v21.data.events import Spec

        if not (folder() / "clauses.npz").exists() or not (folder() / "force-clean.npz").exists():
            self.skipTest("the features of the main dataset are not here")
        tools, said = ("T1", "T2", "T3"), list(clauses.store().values())
        assets = fit_assets({u: series(u, events.released()[u]) for u in tools}, tools, 3000.0)
        for spec in (Spec(), Spec(contradict=True, onset=3, length=4, family="contradiction")):
            s = streams.stream(events.events("T1", spec), spec.view, assets, clauses.store())
            s = {k: v[:12] if hasattr(v, "__getitem__") and not isinstance(v, dict) and len(v) == len(s["valid"]) else v for k, v in s.items()}
            r = releases.annotate(s)["release"]
            self.assertTrue(np.array_equal(r[:, :2] >= 0, s["fresh"][:, :2]))
            self.assertTrue(np.array_equal(r[:, 2:6] >= 0, s["slot_mask"]))
            self.assertTrue((r[:, 6:] >= 0).any())
            for i, j in np.argwhere(r[:, 2:6] >= 0):
                self.assertTrue(np.array_equal(said[r[i, 2 + j]], s["slots"][i][j]))


class Text(unittest.TestCase):
    def setUp(self):
        from transformers import Qwen3Config, Qwen3Model

        torch.manual_seed(0)
        self.net = Qwen3Model(Qwen3Config(vocab_size=50, hidden_size=16, intermediate_size=32, num_hidden_layers=5, num_attention_heads=2,
                                          num_key_value_heads=1, head_dim=8, max_position_embeddings=64, attn_implementation="eager")).eval()
        self.ids = torch.randint(1, 50, (3, 7))
        self.mask = torch.tensor([[1] * 7, [0, 0] + [1] * 5, [0] * 6 + [1]])

    def test_start_is_the_frozen_model(self):
        from wp04.encoders import last_valid

        with torch.no_grad():
            want = last_valid(self.net(input_ids=self.ids, attention_mask=self.mask, use_cache=False).last_hidden_state, self.mask)[:, 0]
        tail = adaptive.TextTail(copy.deepcopy(self.net), independent=1).eval()
        x, _ = tail(*adaptive.TextTail.prefix(self.net, self.ids, self.mask), self.mask)
        torch.testing.assert_close(x[:, -1, 0], want, atol=1e-5, rtol=0)

        class Tokens:
            def __call__(tok, texts, **_):  # noqa: N805
                return dict(input_ids=self.ids, attention_mask=self.mask)

        torch.testing.assert_close(adaptive.text_depths(self.net, Tokens(), ["a", "b", "c"]), x[:, :, 0].detach(), atol=1e-5, rtol=0)

    def test_text_needs_independent_material(self):
        with self.assertRaises(ValueError):
            adaptive.TextTail(self.net, adapt=True, independent=0)


class Batch(unittest.TestCase):
    """Rows of a real stream are found, and the recomputed batch reaches the updates."""

    def test_refresh(self):
        torch.manual_seed(0)

        class Memory:
            def get(self, kind, rows):
                n = len(rows)
                g = torch.Generator().manual_seed(int(rows.sum()))
                if kind == "text":
                    return (torch.randn(n, 4, 1024, generator=g),)
                if kind == "image":
                    return torch.randn(n, 2, 9, 384, generator=g), torch.randn(n, 257, 384, generator=g)
                return torch.randn(5 * n, 2, 256, generator=g), torch.randn(5 * n, 33, 256, generator=g), torch.arange(5 * n) % 12 + 12 * (torch.arange(5 * n) // 5), n

        nets = dict(force=copy.deepcopy(backbone("force").backbone), image=copy.deepcopy(backbone("image").backbone))
        enc = adaptive.AdaptiveEncoders("E2", backbones=nets).eval()
        release = torch.full((2, 3, 12), -1)
        release[0, 0, 0], release[1, 2, 0], release[0, 1, 1], release[0, 0, 2], release[1, 1, 7] = 4, 4, 9, 3, 5
        b = dict(release=release, force_x=torch.zeros(2, 3, 3, 4, 256), image_x=torch.zeros(2, 3, 9, 384), slots=torch.zeros(2, 3, 4, 1024),
                 alt_status=torch.zeros(2, 3, 6, 1024))
        out = enc(b, Memory())
        self.assertTrue(torch.equal(out["force_x"][0, 0], out["force_x"][1, 2]))  # one recording, one representation
        self.assertEqual([bool(out["force_x"][i, j].any()) for i, j in ((0, 0), (0, 1), (1, 2))], [True, False, True])
        self.assertTrue(out["image_x"][0, 1].any() and out["slots"][0, 0, 0].any() and out["alt_status"][1, 1, 1].any())
        self.assertFalse(out["slots"][0, 0, 1:].any())
        self.assertFalse(b["force_x"].any())  # the batch itself is left alone
        sum(out[k].square().sum() for k in ("force_x", "image_x", "slots")).backward()
        g = enc.groups()
        self.assertEqual(g["opened"], [])
        self.assertTrue(any(p.grad is not None and p.grad.any() for p in g["low_rank"]) and any(p.grad is not None and p.grad.any() for p in g["mix"]))
        enc.open(1)
        self.assertTrue(enc.groups()["opened"])
        self.assertIs(adaptive.AdaptiveEncoders("E0")(b, None), b)


if __name__ == "__main__":
    unittest.main()
