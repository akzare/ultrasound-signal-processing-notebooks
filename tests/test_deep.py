import numpy as np
import pytest

pytest.importorskip("tensorflow")

from us_sim import deep, lesions  # noqa: E402


def test_tflite_outputs_match_keras():
    x, m, _ = lesions.make_dataset(32, seed=0, size=32)
    model = deep.build_unet(32, width=4)
    model.fit(x[..., None], m[..., None].astype("float32"), epochs=2, verbose=0)
    reference = model.predict(x[..., None], verbose=0)[..., 0]
    for int8, tolerance in ((False, 1e-5), (True, 0.05)):
        out = deep.run_tflite(deep.to_tflite(model, x, int8), x)
        assert np.abs(out - reference).max() < tolerance


def test_image_score_uses_top_pixels():
    p = np.zeros((2, 8, 8))
    p[1, :4] = 1.0
    np.testing.assert_allclose(deep.image_score(p, top=4), [0, 1])
