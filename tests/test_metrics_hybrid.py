# tests/test_metrics_hybrid.py
import math
import numpy as np
import torch
import pytest

from treemort.modeling.optimizer_loss_config import configure_loss_and_metrics


class DummyConf:
    def __init__(
        self,
        segment_threshold=0.5,
        activation="sigmoid",
        centroid_max_distance_px=50,
        instance_iou_threshold=0.4,
    ):
        self.loss = "hybrid"
        self.segment_threshold = segment_threshold
        self.activation = activation
        self.centroid_max_distance_px = centroid_max_distance_px
        self.instance_iou_threshold = instance_iou_threshold


def _make_batch(
    H=4, W=4,
    true_block=((1, 2), (1, 2)),      # (row_start,row_end_excl), (col_start,col_end_excl)
    pred_block=((1, 2), (1, 2)),      # same format; choose different to create partial/no overlap
    pred_logit_pos=+6.0,              # sigmoid ~ 0.9975
    pred_logit_neg=-6.0,              # sigmoid ~ 0.0025
):
    """
    Build a single-sample (B=1) batch:
      - pred logits: shape (1, 1, H, W)
      - target: shape (1, 4, H, W) with channel 0 = true mask, channel 3 = buffer mask (all ones)
    """
    # True mask
    true_mask = torch.zeros((H, W), dtype=torch.float32)
    (rs, re), (cs, ce) = true_block
    true_mask[rs:re+1, cs:ce+1] = 1.0  # inclusive end indices for a small 2x2 block by default

    # Pred logits (single-channel)
    pred_logits = torch.full((H, W), pred_logit_neg, dtype=torch.float32)
    (prs, pre), (pcs, pce) = pred_block
    pred_logits[prs:pre+1, pcs:pce+1] = pred_logit_pos

    # Target has at least 4 channels: 0=true mask, 3=buffer (all ones)
    target = torch.zeros((4, H, W), dtype=torch.float32)
    target[0] = true_mask
    target[3] = 1.0  # buffer mask everywhere

    # Add batch & channel dims
    pred = pred_logits.unsqueeze(0).unsqueeze(0)   # (1,1,H,W)
    target = target.unsqueeze(0)                   # (1,4,H,W)
    return pred, target, true_mask, pred_logits


@pytest.mark.parametrize("seg_thresh", [0.5])
def test_metrics_hybrid_sigmoid_perfect_match(seg_thresh):
    """
    Perfect match: pred == true (after sigmoid & thresholding).
    Expect all segment/pixel/instance metrics to be 1.0, and centroid error = 0, tree_iou = 1.0.
    """
    conf = DummyConf(segment_threshold=seg_thresh, activation="sigmoid")
    _, metrics_fn = configure_loss_and_metrics(conf)

    pred, target, true_mask, _ = _make_batch(
        H=4, W=4,
        true_block=((1, 2), (1, 2)),
        pred_block=((1, 2), (1, 2)),
        pred_logit_pos=+6.0,
        pred_logit_neg=-6.0,
    )

    m = metrics_fn(pred, target)

    # Segmentation-level
    assert torch.isclose(m["iou_segments"], torch.tensor(1.0), atol=1e-6)
    assert torch.isclose(m["f_score_segments"], torch.tensor(1.0), atol=1e-6)

    # Pixel-level (area-based) metrics
    for k in ["pixel_precision", "pixel_recall", "pixel_f1_score"]:
        assert torch.isclose(m[k], torch.tensor(1.0), atol=1e-6)

    # Instance-level (centroid-based)
    assert math.isclose(m["instance_precision"], 1.0, rel_tol=1e-9)
    assert math.isclose(m["instance_recall"], 1.0, rel_tol=1e-9)
    assert math.isclose(m["instance_f1_score"], 1.0, rel_tol=1e-9)
    assert math.isclose(m["centroid_err"], 0.0, rel_tol=1e-9)
    assert m["tp"] == 1 and m["fp"] == 0 and m["fn"] == 0
    assert m["pred_peaks"] == 1 and m["true_peaks"] == 1

    # Tree IoU via Hungarian on instance IoUs
    assert math.isclose(m["tree_iou"], 1.0, rel_tol=1e-9)


@pytest.mark.parametrize("seg_thresh", [0.5])
def test_metrics_hybrid_sigmoid_no_overlap(seg_thresh):
    """
    No overlap: pred all background, true has a 2x2 block.
    Expect segment IoU/F-score = 0, pixel precision/recall/F1 = 0,
    instance TP=0, FP=0, FN=1, instance precision/recall/F1 = 0,
    centroid_err is NaN (no matches), and tree_iou = 0.
    """
    conf = DummyConf(segment_threshold=seg_thresh, activation="sigmoid")
    _, metrics_fn = configure_loss_and_metrics(conf)

    # pred_block outside image by choosing negative size (we won't set any positive logits)
    pred, target, true_mask, _ = _make_batch(
        H=4, W=4,
        true_block=((1, 2), (1, 2)),
        pred_block=((0, -1), (0, -1)),  # no positive region
        pred_logit_pos=+6.0,
        pred_logit_neg=-6.0,
    )

    m = metrics_fn(pred, target)

    # Segmentation-level
    assert torch.isclose(m["iou_segments"], torch.tensor(0.0), atol=1e-6)
    assert torch.isclose(m["f_score_segments"], torch.tensor(0.0), atol=1e-6)

    # Pixel-level
    for k in ["pixel_precision", "pixel_recall", "pixel_f1_score"]:
        assert torch.isclose(m[k], torch.tensor(0.0), atol=1e-6)

    # Instance-level (centroid-based)
    assert math.isclose(m["instance_precision"], 0.0, rel_tol=1e-9)
    assert math.isclose(m["instance_recall"], 0.0, rel_tol=1e-9)
    assert math.isclose(m["instance_f1_score"], 0.0, rel_tol=1e-9)
    assert m["tp"] == 0 and m["fp"] == 0 and m["fn"] == 1
    assert m["pred_peaks"] == 0 and m["true_peaks"] == 1

    # centroid_err should be NaN when there are no matches
    assert isinstance(m["centroid_err"], float) and math.isnan(m["centroid_err"])

    # Tree IoU should be 0 when there are no matched instances
    assert math.isclose(m["tree_iou"], 0.0, rel_tol=1e-9)


@pytest.mark.parametrize("seg_thresh", [0.5])
def test_metrics_hybrid_sigmoid_partial_overlap(seg_thresh):
    """
    Partial overlap: true block at (1..2,1..2), pred block shifted by one pixel (1..2,2..3).
    The intersection is a 2x1 or 1x2 strip => IoU and F1 should be < 1 but > 0.
    We verify expected numeric values exactly for IoU/F1 under the given construction.
    """
    conf = DummyConf(segment_threshold=seg_thresh, activation="sigmoid")
    _, metrics_fn = configure_loss_and_metrics(conf)

    pred, target, true_mask, _ = _make_batch(
        H=4, W=4,
        true_block=((1, 2), (1, 2)),   # cells: (1,1),(1,2),(2,1),(2,2) => area 4
        pred_block=((1, 2), (2, 3)),   # cells: (1,2),(1,3),(2,2),(2,3) => area 4
        pred_logit_pos=+6.0,
        pred_logit_neg=-6.0,
    )

    m = metrics_fn(pred, target)

    # Expected intersection = 2 cells: (1,2),(2,2)
    inter = 2.0
    area_true = 4.0
    area_pred = 4.0
    union = area_true + area_pred - inter  # 6
    expected_iou = inter / union           # 2/6 = 0.333333...
    expected_precision = inter / area_pred # 2/4 = 0.5
    expected_recall = inter / area_true    # 2/4 = 0.5
    expected_f1 = 2 * expected_precision * expected_recall / (expected_precision + expected_recall)  # 0.5

    # Segmentation IoU/F-score (via masked_iou/masked_f1)
    assert torch.isclose(m["iou_segments"], torch.tensor(expected_iou), atol=1e-6)
    assert torch.isclose(m["f_score_segments"], torch.tensor(expected_f1), atol=1e-6)

    # Pixel-level metrics
    assert torch.isclose(m["pixel_precision"], torch.tensor(expected_precision), atol=1e-6)
    assert torch.isclose(m["pixel_recall"], torch.tensor(expected_recall), atol=1e-6)
    assert torch.isclose(m["pixel_f1_score"], torch.tensor(expected_f1), atol=1e-6)

    # Instance-level: each mask has a single connected component, centroids are one pixel apart horizontally.
    # With centroid_max_distance_px=50, they will be matched => TP=1, FP=0, FN=0, centroid_err = distance ~1.0.
    assert math.isclose(m["instance_precision"], 1.0, rel_tol=1e-9)
    assert math.isclose(m["instance_recall"], 1.0, rel_tol=1e-9)
    assert math.isclose(m["instance_f1_score"], 1.0, rel_tol=1e-9)
    assert m["tp"] == 1 and m["fp"] == 0 and m["fn"] == 0
    # Centroid distance should be exactly 1 pixel in this construction
    assert math.isclose(m["centroid_err"], 1.0, rel_tol=1e-9)

    # Tree IoU at instance level uses IoU threshold (default 0.4).
    # Here instance IoU between the two blobs = 2/6 ≈ 0.3333, which is < 0.4,
    # so they won't count as a TP for tree_iou and thus tree_iou = 0.
    assert math.isclose(m["tree_iou"], 0.0, rel_tol=1e-9)