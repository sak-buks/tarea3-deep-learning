"""Pruebas unitarias: RLE, métricas con casos conocidos, estadística, calibración, deriva, particiones."""
import numpy as np, pandas as pd, pytest
from tarea3.rle import rle_decode, rle_encode, instances_to_label_map
from tarea3.metrics_seg import (dice_iou, hausdorff95, sartorius_score, panoptic_quality, aji,
                                error_taxonomy, instance_prf, boundary_f1)
from tarea3.stats import bootstrap_ci, compare_models, holm_adjust, cliffs_delta
from tarea3.calib import softmax, fit_temperature, expected_calibration_error, psi
from tarea3.splits import grouped_train_val_test, minhash_near_duplicates
from tarea3.config import set_global_seed

rng = np.random.default_rng(0)


def test_rle_roundtrip():
    m = np.zeros((40, 50), np.uint8); m[5:15, 10:30] = 1; m[25:35, 5:20] = 1
    assert (rle_decode(rle_encode(m), m.shape) == m).all()


def test_rle_out_of_bounds():
    with pytest.raises(ValueError):
        rle_decode("1990 20", (40, 50))


def test_label_map_overlap_first_wins():
    a = np.zeros((10, 10), np.uint8); a[2:6, 2:6] = 1
    b = np.zeros((10, 10), np.uint8); b[4:8, 4:8] = 1
    lbl = instances_to_label_map([rle_encode(a), rle_encode(b)], (10, 10))
    assert lbl[5, 5] == 1 and lbl[7, 7] == 2


def test_instance_metrics_known():
    gt = np.zeros((64, 64), np.int32); gt[5:25, 5:25] = 1; gt[35:60, 35:60] = 2
    assert abs(sartorius_score(gt, gt) - 1.0) < 1e-12
    assert sartorius_score(gt, np.zeros_like(gt)) == 0.0
    pq, sq, rq = panoptic_quality(gt, gt); assert abs(pq - 1) < 1e-12
    assert abs(aji(gt, gt) - 1) < 1e-12
    pr = gt.copy(); pr[pr == 2] = 0                       # una célula omitida
    assert instance_prf(gt, pr)["recall"] == 0.5
    assert error_taxonomy(gt, pr)["omitida"] == 1


def test_taxonomy_merge_split():
    gt = np.zeros((40, 40), np.int32); gt[5:15, 5:15] = 1; gt[5:15, 15:25] = 2
    merged = (gt > 0).astype(np.int32)
    assert error_taxonomy(gt, merged)["fusionada"] == 1
    gt2 = np.zeros((40, 40), np.int32); gt2[5:25, 5:25] = 1
    sp = np.zeros_like(gt2); sp[5:25, 5:15] = 1; sp[5:25, 15:25] = 2
    assert error_taxonomy(gt2, sp)["dividida"] == 1


def test_dice_iou_relation():
    a = rng.random((64, 64)) > 0.5; b = rng.random((64, 64)) > 0.5
    d, j = dice_iou(a, b); assert abs(d - 2 * j / (1 + j)) < 1e-6


def test_hausdorff_and_boundary():
    s1 = np.zeros((60, 60), bool); s1[10:40, 10:40] = True
    s2 = np.zeros((60, 60), bool); s2[10:40, 13:43] = True
    assert 2.0 <= hausdorff95(s1, s2) <= 4.0
    assert boundary_f1(s1, s1) == 1.0


def test_stats():
    n = 80; base = rng.normal(0.6, 0.05, n)
    sc = pd.DataFrame({"M1": base, "M2": base + 0.05 + rng.normal(0, 0.01, n), "M3": base + rng.normal(0, 0.01, n)})
    res = compare_models(sc)
    assert res["friedman_p"] < 0.05
    pw = res["pairwise"].set_index(["A", "B"])
    assert pw.loc[("M1", "M2"), "reject"] and not pw.loc[("M1", "M3"), "reject"]
    m, lo, hi = bootstrap_ci(sc["M2"]); assert lo < m < hi
    assert list(holm_adjust([0.01, 0.04, 0.03])) == pytest.approx([0.03, 0.06, 0.06])
    assert cliffs_delta([2, 3], [0, 1]) == 1.0


def test_calibration():
    z = rng.normal(0, 1, (4000, 3)); p_true = softmax(z)
    y = np.array([rng.choice(3, p=p) for p in p_true])
    logits = 3 * z; T = fit_temperature(logits, y)
    assert 2.0 < T < 4.0
    assert expected_calibration_error(softmax(logits / T), y) < expected_calibration_error(softmax(logits), y)
    assert (softmax(logits / T).argmax(1) == softmax(logits).argmax(1)).all()


def test_drift():
    ref = rng.normal(0, 1, 5000)
    assert psi(ref, rng.normal(0, 1, 5000)) < 0.05 and psi(ref, rng.normal(1, 1, 5000)) > 0.25


def test_grouped_split_no_leak():
    df = pd.DataFrame({"g": np.repeat(np.arange(70), 3), "c": np.tile(["a", "b", "c"], 70)})
    out = grouped_train_val_test(df, "g", "c")
    for a, b in [("train", "test"), ("train", "val"), ("val", "test")]:
        assert not set(out[out.split == a].g) & set(out[out.split == b].g)


def test_minhash_finds_duplicate():
    t = ["the quick brown fox jumps over the lazy dog again and again " * 3,
         "the quick brown fox jumps over the lazy dog again and again " * 3 + "x",
         "completely different text about cells and microscopes " * 3]
    assert (0, 1) in minhash_near_duplicates(t, threshold=0.7)


def test_seed_determinism():
    set_global_seed(1); a = np.random.rand(3); set_global_seed(1); b = np.random.rand(3)
    assert (a == b).all()
