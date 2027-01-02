"""The example scripts with their real data, and our own DAS against its recorded scores.

About a minute. The numbers printed in the README must be those that the scripts print.
"""

from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from us_sim import beamform, picmus
from us_sim import beamformer_score as scoring

ROOT = Path(__file__).resolve().parents[1]
README = (ROOT / "README.md").read_text(encoding="utf-8")
# Scores of our DAS at 1 and 11 angles: lateral and axial width, CNR, gCNR, KS distance.
# Simulated phantom: recorded on 2027-01-01. PICMUS phantom: run picmus-v1, in docs/VALIDATION.md.
RECORDED = {
    "simulated": {1: (0.7393891, 0.4002099, 10.2180340, 0.9086932, 0.9131257),
                  11: (0.4817175, 0.4020200, 13.6699024, 0.9853179, 0.9903115)},
    "PICMUS": {1: (0.9016698, 0.5816709, 8.2666967, 0.8485648, 0.8519029),
               11: (0.5582027, 0.5713365, 11.3608789, 0.9310843, 0.9372853)},
}


def load_example(name):
    # Import an example script as a module
    spec = spec_from_file_location(name, ROOT / f"examples/{name}.py")
    module = module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture(scope="module")
def phantom():
    return scoring.simulated_scene()  # simulated only once, because it takes 15 s


def das_from_a_user(rf, elements, angle, fs, c, pixels):
    # Our DAS as somebody else would pass it in, with the settings written out
    return beamform.das(rf, elements, pixels, fs, angle, f_number=1.75, window="tukey25", c=c,
                        upsample=8, normalise=False)


def check_recorded(scores, recorded):
    for count, values in recorded.items():
        for name, value in zip(scoring.ROWS, values):
            # One pixel more or less above a threshold changes gCNR and KS distance by about 0.0005
            share = name in ("gcnr", "ks_distance")
            tolerance = {"abs": 1e-3} if share else {"rel": 1e-5}
            assert scores[count][name] == pytest.approx(value, **tolerance), (count, name)


def test_our_das_reproduces_its_recorded_scores_on_simulated_data(phantom):
    check_recorded(scoring.mean_scores(das_from_a_user, [phantom]), RECORDED["simulated"])


def test_our_das_reproduces_its_recorded_scores_on_picmus():
    files = [ROOT / picmus.DATA_FOLDER / picmus.FILES[name].name
             for name in ("phantom-wires", "phantom-cysts")]
    if not all(path.exists() for path in files):
        pytest.skip("needs the PICMUS files: python -m us_sim.fetch_picmus")
    scenes = scoring.picmus_scenes(ROOT / picmus.DATA_FOLDER)
    check_recorded(scoring.mean_scores(das_from_a_user, scenes), RECORDED["PICMUS"])


def printed_rows(text):
    # The lines of a printed table that hold scores
    return [line for line in text.splitlines() if line.startswith(
        ("Lateral", "Axial", "CNR, dB", "gCNR  ", "KS distance  "))]


def test_first_image_prints_what_the_readme_shows(phantom, monkeypatch, tmp_path, capsys):
    monkeypatch.setattr(scoring, "simulated_scene", lambda: phantom)
    picture = tmp_path / "first_image.png"
    assert load_example("first_image").main(["--output", str(picture)]) == 0
    rows = printed_rows(capsys.readouterr().out)
    assert len(rows) == 2 and all(row in README for row in rows), rows
    assert Image.open(picture).width > 800


def test_my_beamformer_prints_what_the_readme_shows(phantom, monkeypatch, capsys):
    monkeypatch.setattr(scoring, "simulated_scene", lambda seed: phantom)
    assert load_example("my_beamformer").main([]) == 0
    rows = printed_rows(capsys.readouterr().out)
    assert len(rows) == 5 and all(row in README for row in rows), rows


def test_readme_figure_is_drawn_from_a_run(monkeypatch, tmp_path):
    # Speckle in place of the recorded images, with a bright pixel block at every wire
    figure = load_example("picmus_figure")
    x, z = picmus.image_axes()
    image = np.hypot(*np.random.default_rng(0).standard_normal((2, z.size, x.size)))
    for point_x, point_z in picmus.POINTS["phantom-wires"]:
        image[np.hypot(x - point_x, z[:, None] - point_z) < 0.3e-3] = 100.0
    images = {f"{name}.{kind}.{count}": image for name in picmus.FILES
              for kind in ("published", "filtered") for count in (1, 11, 75)}
    monkeypatch.setattr(
        figure, "read_run", lambda *args: ({"angles": [1, 11, 75], "pixel_step": 1}, {}, images))
    assert figure.main(["any-folder", "--output", str(tmp_path / "figure.png")]) == 0
    picture = Image.open(tmp_path / "figure.png")
    assert picture.mode == "L" and picture.width > 1500
