import numpy as np
import torch

from experiments.hypernet.model import HeadLayout, encode
from experiments.slices.patches import fit_patch_decoders, grid_positions, patch_indices
from experiments.slices.transformer import PatchTransformer, sequence_predictor
from models.interfaces import build_model

IN, OUT, LABELS, GRID = 10, 7, 2, 2
OPT, SCHED = {"name": "adam", "initial_lr": 1e-3}, {"name": "cosine"}


def test_patches_cover_the_slice_once_row_major():
    for shape, axis in (((7, 9, 1), 2), ((1, 6, 5), 0)):
        parts = patch_indices(shape, axis, 3)
        assert len(parts) == 9
        flat = torch.cat(parts).sort().values
        assert torch.equal(flat, torch.arange(int(np.prod(shape))))
        in_plane = [a for a in range(3) if a != axis]
        coords = np.stack(np.unravel_index(parts[1].numpy(), shape), -1)[:, in_plane]   # row 0, column 1
        rows, cols = (np.array_split(np.arange(shape[a]), 3) for a in in_plane)
        assert set(coords[:, 0]) == set(rows[0]) and set(coords[:, 1]) == set(cols[1])
    assert torch.equal(grid_positions(2), torch.tensor([[0., 0.], [0., 1.], [1., 0.], [1., 1.]]))


def _model():
    torch.manual_seed(0)
    model = build_model({"encoder_layers": 1, "decoder_layers": 2, "hidden_dim": 16, "decoder_hidden_dim": 4},
                        out_features=1)
    for p in model.encoder.parameters():
        p.requires_grad_(False)
    return model


def test_batched_fit_equals_fitting_each_patch_alone():
    model = _model()
    init = HeadLayout(model.decoder[0]).unflatten(HeadLayout(model.decoder[0]).flatten(model.decoder[0]))
    torch.manual_seed(1)
    feats = [encode(model, torch.rand(n, 3) * 2 - 1).detach() for n in (12, 7)]
    targets = [torch.randn(n, 1) for n in (12, 7)]
    pad = lambda xs: torch.stack([torch.cat([x, x.new_zeros(12 - len(x), x.shape[1])]) for x in xs])
    mask = torch.arange(12)[None] < torch.tensor([12, 7])[:, None]
    together, mse = fit_patch_decoders(model, init, pad(feats), pad(targets), mask, 30, OPT, SCHED)
    for b in range(2):
        alone, mse_b = fit_patch_decoders(model, init, feats[b][None], targets[b][None],
                                          torch.ones(1, len(feats[b]), dtype=torch.bool), 30, OPT, SCHED)
        assert torch.allclose(together[b], alone[0], atol=1e-5) and torch.allclose(mse[b], mse_b[0], atol=1e-6)
    assert mse.max() < torch.stack([t.var() for t in targets]).max()      # it learned something


def _items(cases=("a", "b"), lengths=(4, 3)):
    torch.manual_seed(0)
    items = []
    for case, n in zip(cases, lengths):
        for k in range(n):
            patches = torch.randn(GRID * GRID, IN)
            for label in range(LABELS):
                items.append({"case_id": case, "modality": "MRI", "k": k, "position": k / (n - 1),
                              "label_index": label, "x": torch.zeros(1), "patches": patches})
    return items


def _net(context=True):
    torch.manual_seed(0)
    net = PatchTransformer(IN, OUT, GRID, LABELS, d_model=16, layers=2, heads=4, context=context)
    net.set_reference(torch.randn(20, IN), torch.randn(LABELS, OUT), torch.rand(OUT) + 0.5)
    torch.nn.init.normal_(net.head.weight)
    return net.eval()


def test_starts_at_the_base_decoder():
    torch.manual_seed(0)
    net = PatchTransformer(IN, OUT, GRID, LABELS, d_model=16, layers=2, heads=4).eval()
    net.set_reference(torch.randn(20, IN), torch.randn(LABELS, OUT), torch.ones(OUT))
    items = _items()
    out = sequence_predictor(net, items, "cpu")(items)
    assert torch.equal(out, net.base[torch.tensor([i["label_index"] for i in items])])


def test_padding_and_batching_do_not_change_a_prediction():
    for context in (True, False):
        net, items = _net(context), _items()
        predict = sequence_predictor(net, items, "cpu")
        short = [i for i in items if i["case_id"] == "b"]         # 3 slices, padded to 4 when batched
        with torch.no_grad():
            together, alone = predict(items), predict(short)
        idx = [n for n, i in enumerate(items) if i["case_id"] == "b"]
        assert torch.isfinite(together).all() and torch.allclose(alone, together[idx], atol=1e-5)


def test_context_reaches_other_slices_only_with_context():
    items = _items()
    edit = lambda i: i["case_id"] == "a" and i["k"] == 0
    changed = [{**i, "patches": i["patches"] + (1.0 if edit(i) else 0.0)} for i in items]
    for context, should_change in ((True, True), (False, False)):
        net = _net(context)
        with torch.no_grad():
            a = sequence_predictor(net, items, "cpu")(items)
            b = sequence_predictor(net, changed, "cpu")(changed)
        own = [n for n, i in enumerate(items) if edit(i)]
        other = [n for n, i in enumerate(items) if i["case_id"] == "a" and i["k"] != 0]
        case_b = [n for n, i in enumerate(items) if i["case_id"] == "b"]
        assert not torch.allclose(a[own], b[own], atol=1e-6)                # its own slice always
        assert (not torch.allclose(a[other], b[other], atol=1e-6)) == should_change
        assert torch.allclose(a[case_b], b[case_b], atol=1e-6)


def test_patch_position_matters():
    items = _items()
    swapped = [{**i, "patches": i["patches"].flip(0)} for i in items]
    net = _net()
    with torch.no_grad():
        a = sequence_predictor(net, items, "cpu")(items)
        b = sequence_predictor(net, swapped, "cpu")(swapped)
    assert not torch.allclose(a, b, atol=1e-6)
