import numpy as np
import pytest

from agent.detector import detect, detect_classical
from conftest import DEFECT_SITES


def _covers(region, px, py, slack=12):
    return (region.x - slack <= px <= region.x + region.w + slack
            and region.y - slack <= py <= region.y + region.h + slack)


def test_finds_every_planted_defect(board):
    regions = detect_classical(board)
    for px, py in DEFECT_SITES:
        assert any(_covers(r, px, py) for r in regions), \
            f"missed the defect planted at ({px}, {py})"


def test_planted_defects_outrank_legitimate_features(board):
    """The three planted defects must be the three highest-scoring regions.

    This is what lets the agent see the real flaws first even when the
    detector also fires on pads and traces.
    """
    regions = detect_classical(board)
    top3 = regions[:3]
    for px, py in DEFECT_SITES:
        assert any(_covers(r, px, py) for r in top3), \
            f"defect at ({px}, {py}) did not make the top 3"


def test_clean_surface_yields_nothing(blank):
    assert detect_classical(blank) == []


def test_respects_max_regions(board):
    assert len(detect_classical(board, max_regions=5)) <= 5


def test_multiscale_catches_wide_defects():
    """A defect wider than the small median window is still found.

    Single-scale background subtraction is blind to this; the regression
    this test guards is real.
    """
    img = np.full((400, 400, 3), 120, np.uint8)
    img[180:220, 150:270] = 30          # 120 x 40, far wider than k_small
    regions = detect_classical(img)
    assert any(r.w > 80 for r in regions), \
        "wide defect was absorbed by the background model"


def test_measurements_are_sane(board):
    for r in detect_classical(board):
        assert r.area_px > 0
        assert r.aspect >= 1.0
        assert 0.0 <= r.extent <= 1.0
        assert 0.0 <= r.contrast <= 1.0
        assert r.source == "classical"


def test_backend_dispatch(board):
    assert detect(board, backend="classical")
    with pytest.raises(Exception):
        detect(board, backend="yolo", weights="does-not-exist.pt")


def test_illumination_gradient_is_not_a_defect():
    """A smooth lighting falloff must be absorbed by the background model.

    This is the single most common false positive in real inspection rigs.
    """
    import numpy as np
    yy, xx = np.mgrid[0:400, 0:400].astype(np.float32)
    grad = 200 - 90 * np.hypot((xx - 140) / 320, (yy - 110) / 340) ** 2
    img = cv2.cvtColor(np.clip(grad, 0, 255).astype(np.uint8),
                       cv2.COLOR_GRAY2BGR) if (cv2 := __import__("cv2")) else None
    strong = [r for r in detect_classical(img) if r.contrast > 0.08]
    assert not strong, f"gradient reported as {len(strong)} defect(s)"


def test_area_cap_bounds_the_output_on_a_busy_image():
    """A heavily textured image must not return a mask covering the frame."""
    rng = np.random.default_rng(1)
    img = np.repeat(rng.integers(0, 255, (400, 400, 1), dtype=np.uint8), 3, axis=2)
    regions = detect_classical(img, max_regions=200)
    flagged = sum(r.area_px for r in regions)
    assert flagged < 0.25 * 400 * 400, "mask ran away on a noisy image"
