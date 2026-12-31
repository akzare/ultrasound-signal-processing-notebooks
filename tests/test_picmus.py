"""Tests of the PICMUS stage: download, loader, scores, images, noise judgement and gates.

No PICMUS data is used. Small synthetic files and images take its place.
"""

import hashlib
import json
from http.server import BaseHTTPRequestHandler, HTTPServer
from threading import Thread

import numpy as np
import pytest

from us_sim import beamform, fetch_picmus, picmus, picmus_analysis, picmus_validation, runs

WAVELENGTH = 1540.0 / 5.208e6  # m
X, Z = picmus.image_axes()


# --- Download ---------------------------------------------------------------------------------


@pytest.fixture
def server():
    # A web server that sends 5 MB. It breaks off the first answer after 2 MB.
    content = np.random.default_rng(0).bytes(5_000_000)

    class Handler(BaseHTTPRequestHandler):
        ranges = []  # the part that each request asked for
        knows_ranges = True

        def do_GET(self):
            # Only one file exists here
            if self.path != "/folder/data.hdf5":
                self.send_error(404)
                return
            wanted = self.headers.get("Range")
            self.ranges.append(wanted)
            # "bytes=123-" asks for everything from byte 123 on
            start = int(wanted[6:-1]) if wanted and self.knows_ranges else 0
            self.send_response(206 if start else 200)
            self.send_header("Content-Length", str(len(content) - start))
            self.end_headers()
            end = 2_000_000 if len(self.ranges) == 1 else None
            self.wfile.write(content[start:end])

        def log_message(self, *args):
            pass  # keep the test output clean

    # Port 0 lets the system choose a free port
    http = HTTPServer(("127.0.0.1", 0), Handler)
    Thread(target=http.serve_forever, daemon=True).start()
    http.content, http.handler = content, Handler
    http.source = f"http://127.0.0.1:{http.server_port}"
    http.file = picmus.DataFile(
        "folder/data.hdf5", len(content), hashlib.sha256(content).hexdigest())
    yield http
    http.shutdown()


@pytest.mark.parametrize("knows_ranges", [True, False])
def test_download_continues_after_an_interruption(server, tmp_path, knows_ranges):
    server.handler.knows_ranges = knows_ranges
    fetch_picmus.fetch(server.file, tmp_path, server.source, pause=0)
    # The second request asks only for the missing part. A server without that ability sends all
    # bytes again, and the file must still be right.
    assert server.handler.ranges == [None, "bytes=2000000-"]
    assert (tmp_path / "data.hdf5").read_bytes() == server.content
    assert not (tmp_path / "data.hdf5.part").exists()
    # A complete file is only checked, not downloaded again
    fetch_picmus.fetch(server.file, tmp_path, server.source)
    assert len(server.handler.ranges) == 2


def test_download_of_an_earlier_run_is_continued(server, tmp_path):
    # The part file of a stopped run holds the first 3 MB
    (tmp_path / "data.hdf5.part").write_bytes(server.content[:3_000_000])
    server.handler.ranges.append("earlier run")
    fetch_picmus.fetch(server.file, tmp_path, server.source, pause=0)
    assert server.handler.ranges[1:] == ["bytes=3000000-"]
    assert (tmp_path / "data.hdf5").read_bytes() == server.content


def test_wrong_checksums_are_refused(server, tmp_path):
    # Damaged data in the part file spoils the result: nothing may get the real name
    (tmp_path / "data.hdf5.part").write_bytes(bytes(3_000_000))
    server.handler.ranges.append("earlier run")
    with pytest.raises(ValueError, match="wrong checksum"):
        fetch_picmus.fetch(server.file, tmp_path, server.source, pause=0)
    assert not list(tmp_path.iterdir())  # the damaged part is gone, so the next run starts afresh
    # A file with the real name but other content is reported, not replaced
    (tmp_path / "data.hdf5").write_bytes(b"something else")
    with pytest.raises(ValueError, match="delete it"):
        fetch_picmus.fetch(server.file, tmp_path, server.source)


def test_download_gives_up_with_a_clear_message(tmp_path, server, monkeypatch):
    # A refused file is reported at once
    missing = picmus.DataFile("folder/other.hdf5", 10, "")
    with pytest.raises(OSError, match="404"):
        fetch_picmus.fetch(missing, tmp_path, server.source, pause=0)
    # Without a server every attempt fails. What was loaded so far is kept.
    monkeypatch.setattr(fetch_picmus, "ATTEMPTS", 2)
    (tmp_path / "data.hdf5.part").write_bytes(server.content[:1000])
    with pytest.raises(ConnectionError, match="1000 bytes so far are kept"):
        fetch_picmus.fetch(server.file, tmp_path, "http://127.0.0.1:9", pause=0)
    assert (tmp_path / "data.hdf5.part").stat().st_size == 1000


# --- Loader -----------------------------------------------------------------------------------


def write_file(path, rf, tracks=True, late=0.0):
    # A file in the zea format. rf has the shape (transmissions, elements, samples).
    h5py = pytest.importorskip("h5py")
    x = (np.arange(rf.shape[1]) - (rf.shape[1] - 1) / 2) * 0.3e-3
    first = -np.min(x * np.sin(picmus.ANGLES)[:, None], axis=1) / 1540.0
    with h5py.File(path, "w") as file:
        root = file.create_group("tracks/track_0") if tracks else file
        # Order in the file: frames, transmissions, samples, elements, channels
        data = rf.transpose(0, 2, 1)[None, ..., None].astype(np.float32)
        root.create_dataset("data/raw_data", data=data, compression="gzip")
        root["scan/polar_angles"] = picmus.ANGLES.astype(np.float32)
        root["scan/initial_times"] = first + late
        root["scan/sampling_frequency"] = np.float32(20.832e6)
        root["scan/center_frequency"] = np.array([5.208e6])  # with an extra axis
        root["scan/sound_speed"] = 1540.0
        file["probe/probe_geometry"] = np.column_stack([x, 0 * x, 0 * x])


@pytest.mark.parametrize("tracks", [True, False])
def test_loader_returns_elements_before_samples(tmp_path, tracks):
    rf = np.random.default_rng(0).standard_normal((75, 4, 30)).astype(np.float32)
    write_file(tmp_path / "a.hdf5", rf, tracks)
    data = picmus.load(tmp_path / "a.hdf5")
    np.testing.assert_array_equal(data.rf, rf)
    np.testing.assert_allclose(data.elements[:, 0], [-0.45e-3, -0.15e-3, 0.15e-3, 0.45e-3])
    np.testing.assert_allclose(np.degrees(data.angles[[0, 37, 74]]), [-16, 0, 16], atol=1e-5)
    assert (data.fs, data.f0, data.c) == (20.832e6, 5.208e6, 1540.0)


def test_loader_refuses_another_time_zero_and_other_data(tmp_path):
    rf = np.zeros((75, 4, 30))
    write_file(tmp_path / "late.hdf5", rf, late=1e-6)
    with pytest.raises(ValueError, match="sample 0"):
        picmus.load(tmp_path / "late.hdf5")
    # Fewer transmissions than angles
    write_file(tmp_path / "short.hdf5", rf[:60])
    with pytest.raises(ValueError, match="does not fit"):
        picmus.load(tmp_path / "short.hdf5")


# --- Scores -----------------------------------------------------------------------------------


def test_axes_and_angle_sets_match_the_challenge():
    assert (len(X), len(Z)) == (387, 609)
    np.testing.assert_allclose([X[0], X[-1], Z[0], Z[-1]], [-19.05e-3, 19.0e-3, 5e-3, 49.95e-3],
                               atol=0.02e-3)
    assert [len(s) for s in picmus.ANGLE_SETS.values()] == [1, 11, 75]
    # Every set is centred on 0 degrees
    for chosen in picmus.ANGLE_SETS.values():
        assert np.sum(picmus.ANGLES[list(chosen)]) == pytest.approx(0, abs=np.radians(0.5))


def speckle_with_cyst(center, radius, level_db, seed=0):
    # Independent speckle in every pixel, darker inside the cyst
    noise = np.random.default_rng(seed).standard_normal((2, len(Z), len(X)))
    inside = np.hypot(X - center[0], Z[:, None] - center[1]) < radius
    return np.hypot(*noise) * np.where(inside, 10 ** (level_db / 20), 1.0)


def test_cyst_scores_follow_the_published_definition():
    center, radius = (1e-3, 20e-3), 4e-3
    image = speckle_with_cyst(center, radius, -20)
    got = picmus.cyst_scores(image, X, Z, center, radius)
    # The regions of the PICMUS code: a margin of 1.206 x wavelength x f-number around the edge
    margin = 1.206 * WAVELENGTH * 1.75
    r_in, r_out = radius - margin, radius + margin
    distance = np.sqrt((X[None] - 1e-3) ** 2 + (Z[:, None] - 20e-3) ** 2)
    ring = (distance >= r_out) & (distance <= 1.2 * np.sqrt(r_in**2 + r_out**2))
    level = 20 * np.log10(image)
    a, b = level[distance <= r_in], level[ring]
    # The mean levels differ by 20 dB, and the level of speckle scatters by 5.57 dB
    assert abs(a.mean() - b.mean()) == pytest.approx(20, abs=0.3)
    assert np.sqrt((a.var(ddof=1) + b.var(ddof=1)) / 2) == pytest.approx(5.57, abs=0.1)
    assert got["cnr_db"] == pytest.approx(
        20 * np.log10(abs(a.mean() - b.mean()) / np.sqrt((a.var(ddof=1) + b.var(ddof=1)) / 2)))
    # Exact gCNR of speckle with a power ratio of 100
    assert got["gcnr"] == pytest.approx(0.945, abs=0.02)
    assert got["ks_distance"] == pytest.approx(0.945, abs=0.02)


def spot(x0, z0, lateral, axial):
    # A Gaussian spot with the given -6 dB widths: exp(-x^2 / (2 s^2)) is 0.501 at x = 1.1754 s
    sx, sz = lateral / 2 / 1.1754, axial / 2 / 1.1754
    return np.exp(-0.5 * ((X - x0) / sx) ** 2 - 0.5 * ((Z[:, None] - z0) / sz) ** 2)


def test_point_scores_measure_width_and_place():
    image = spot(3.1e-3, 25.2e-3, 0.8e-3, 0.4e-3) + 2 * spot(9e-3, 25e-3, 1e-3, 1e-3)
    # The brighter spot is outside the 1.8 mm around the expected position
    got = picmus.point_scores(image, X, Z, (3e-3, 25e-3))
    assert got["lateral_mm"] == pytest.approx(0.8, rel=0.02)
    assert got["axial_mm"] == pytest.approx(0.4, rel=0.02)
    assert got["x_mm"] == pytest.approx(3.1, abs=0.05) and got["z_mm"] == pytest.approx(
        25.2, abs=0.04)
    # A spot cut off by the search area has no width
    cut = picmus.point_scores(spot(5e-3, 25e-3, 1e-3, 1e-3), X, Z, (3e-3, 25e-3))
    assert np.isnan(cut["lateral_mm"])


# --- Images and the validation command ---------------------------------------------------------


@pytest.fixture
def small_axes(monkeypatch):
    # A tiny image, so that the tests stay fast
    axes = np.linspace(-1e-3, 1e-3, 5), np.linspace(5e-3, 7e-3, 7)
    monkeypatch.setattr(picmus, "image_axes", lambda: axes)
    return axes


def test_images_compound_the_right_transmissions(small_axes):
    rng = np.random.default_rng(0)
    elements = np.column_stack([np.linspace(-2e-3, 2e-3, 12), np.zeros(12), np.zeros(12)])
    rf = rng.standard_normal((75, 12, 300))
    data = picmus.Recording(rf, elements, picmus.ANGLES, 20.832e6, 5.208e6, 1540.0)
    images = picmus_validation.form_images(data, (1, 11), 1, workers=1)
    points = beamform.pixel_grid(*small_axes)
    # The 11 angles of the PICMUS code, which counts from 1
    chosen = np.array([1, 8, 16, 23, 31, 38, 45, 53, 60, 68, 75]) - 1
    band = (0.665 * 5.208e6, 1.335 * 5.208e6)
    for kind, options in (("published", {"normalise": False}), ("filtered", {"band": band})):
        each = [beamform.das(rf[k], elements, points, 20.832e6, picmus.ANGLES[k], 1.75, "tukey25",
                             upsample=8, **options) for k in chosen]
        np.testing.assert_allclose(images[f"{kind}.11"], np.abs(sum(each)), rtol=1e-4)
        np.testing.assert_allclose(images[f"{kind}.1"], np.abs(each[5]), rtol=1e-4)


def test_noise_is_measured_at_every_depth(monkeypatch):
    # The measurement itself is tested in test_channel_noise.py: here only its arguments matter
    calls = []

    def measure_snr(rf, elements, angles, fs, f0, depth, half_depth, deep, c):
        calls.append((rf.shape, np.abs(elements[:, 0]).min(), deep))
        return {"depth": depth}

    monkeypatch.setattr(picmus_validation.cn, "measure_snr", measure_snr)
    x = (np.arange(128) - 63.5) * 0.3e-3
    elements = np.column_stack([x, 0 * x, 0 * x])
    rf = np.random.default_rng(0).standard_normal((75, 128, 3328), dtype=np.float32)
    rf[..., :2900] *= 10  # echoes down to 107 mm
    data = picmus.Recording(rf, elements, picmus.ANGLES, 20.832e6, 5.208e6, 1540.0)
    got = picmus_validation.measure_noise("phantom-cysts", data, workers=1)
    # Both cysts are among the depths, and only the 40 elements beside them are used
    depths = [row["depth"] for row in got["depths"]]
    assert {15.05e-3, 42.55e-3} <= set(depths) and len(calls) == len(depths)
    assert calls[0][0] == (75, 40, 3328) and calls[0][1] >= 4e-3
    # The noise-only part starts at 108 mm: 2 x 108 mm / 1540 m/s x 20.832 MHz = sample 2922
    assert np.flatnonzero(calls[0][2])[0] == 2922
    assert set(got["record_ratio"]) == {"5 to 50 mm", "5 mm to the end"}
    # A short record has no part without echoes
    short = picmus.Recording(rf[..., :1573], elements, picmus.ANGLES, 20.832e6, 5.208e6, 1540.0)
    calls.clear()
    assert "record_ratio" not in picmus_validation.measure_noise("simulated-cysts", short, 1)
    assert calls[0][2] is None


def fake_images(counts):
    # Points of 0.6 mm by 0.4 mm at their true places, and speckle with 20 dB darker cysts
    images = {}
    for source, points_file in picmus_analysis.POINTS_FILES.items():
        points = sum(spot(x, z + picmus.DEPTH_SHIFT[points_file], 0.6e-3, 0.4e-3)
                     for x, z in picmus.POINTS[points_file])
        radius = picmus.CYST_RADIUS[f"{source}-cysts"]
        inside = sum(np.hypot(X - x, Z[:, None] - z) < radius
                     for x, z in picmus.CYSTS[f"{source}-cysts"])
        noise = np.random.default_rng(1).standard_normal((2, len(Z), len(X)))
        cysts = np.hypot(*noise) * np.where(inside, 0.1, 1.0)
        for kind in ("published", "filtered"):
            for count in counts:
                images[f"{points_file}.{kind}.{count}"] = points.astype(np.float32)
                images[f"{source}-cysts.{kind}.{count}"] = cysts.astype(np.float32)
    return images


def snr_row(depth, snr_db, second_db):
    # A result of channel_noise.measure_snr with a noise power of 1
    total = 1 + 10 ** (snr_db / 10)
    return {"depth": depth, "total_power": total, "total_error": 0.05 * total,
            "neighbour_noise": 1.0, "neighbour_error": 0.02, "neighbour_snr_db": snr_db,
            "quiet_noise": 1.0, "quiet_ratio": 1.0, "quiet_snr_db": second_db}


NOISE = {
    "phantom-cysts": {
        "depths": [snr_row(15.05e-3, 18.0, 17.0), snr_row(42.55e-3, 28.0, 12.0)],
        "record_ratio": {"5 to 50 mm": 0.1}},
    "simulated-cysts": {"depths": [snr_row(24e-3, 40.0, 40.0)]},
}


def test_command_stops_resumes_and_is_analyzed(tmp_path, monkeypatch):
    # Four small files with known checksums take the place of the data
    files = {}
    (tmp_path / "data").mkdir()
    for name in picmus.FILES:
        path = tmp_path / "data" / f"{name}.hdf5"
        path.write_bytes(name.encode())
        files[name] = picmus.DataFile(f"folder/{path.name}", 1, runs.file_sha256(path))
    monkeypatch.setattr(picmus, "FILES", files)
    images, measured = fake_images((1, 11)), []

    def measure_file(name, folder, counts, step, workers):
        if len(measured) == 2:
            measured.append("stop")
            raise KeyboardInterrupt  # stands for a crash or a restart during the third file
        measured.append(name)
        return {"images": {key.removeprefix(f"{name}."): image for key, image in images.items()
                           if key.startswith(f"{name}.")}, "noise": NOISE.get(name, {})}

    # Start the run, let it stop in the middle, then continue it
    monkeypatch.setattr(picmus_validation, "measure_file", measure_file)
    run = tmp_path / "run"
    command = ["--quick", "--data", str(tmp_path / "data"), "--output", str(run)]
    with pytest.raises(KeyboardInterrupt):
        picmus_validation.main(command)
    picmus_validation.main([*command, "--resume"])
    # The two finished files were not measured again
    assert [name for name in measured if name != "stop"] == list(files)
    manifest, results, stored = runs.read_run(run, picmus_validation.RUN_VERSION)
    assert set(stored) == set(images) and results["noise"] == NOISE

    # The analysis of these images. A quick run has every 4th pixel, but the fakes have all.
    manifest_file = run / "manifest.json"
    manifest_file.write_text(json.dumps({**manifest, "pixel_step": 1}), encoding="utf-8")
    picmus_analysis.main([str(run), "--output", str(tmp_path / "analysis")])
    numbers = json.loads((tmp_path / "analysis" / "analysis.json").read_text(encoding="utf-8"))
    quality = {(q["source"], q["angles"], q["measure"]): q for q in numbers["image_quality"]}
    assert len(quality) == 12
    # The simulated axial width of 0.40 mm is right, the lateral width of 0.60 mm is not
    assert quality["simulated", 11, "axial_mm"]["passed"]
    assert not quality["simulated", 11, "lateral_mm"]["passed"]
    assert all(g["passed"] for g in numbers["geometry"])
    text = (tmp_path / "analysis" / "analysis.md").read_text(encoding="utf-8")
    assert "Quick run" in text and "Image quality: **FAIL**" in text and "Geometry: pass" in text

    # A changed data file is refused before any work
    (tmp_path / "data" / "phantom-wires.hdf5").write_bytes(b"changed")
    with pytest.raises(ValueError, match="wrong checksum"):
        picmus_validation.main([*command[:-1], str(tmp_path / "other")])


# --- Gates ------------------------------------------------------------------------------------


def test_position_errors_use_the_documented_shift():
    # Simulated points found 0.2 mm too deep are right; one of them is also 0.1 mm to the side
    points = [{"x_mm": 1e3 * x, "z_mm": 1e3 * z + 0.2}
              for x, z in picmus.POINTS["simulated-points"]]
    points[3]["x_mm"] += 0.1
    errors = picmus_analysis.position_errors(points, "simulated-points")
    assert errors["position_error_mm"] == pytest.approx(0.1)
    assert errors["position_error_unshifted_mm"] == pytest.approx(0.2)
    # The published wire positions themselves are up to 0.69 mm off the data-sheet spacing
    wires = [{"x_mm": 1e3 * x, "z_mm": 1e3 * z} for x, z in picmus.POINTS["phantom-wires"]]
    errors = picmus_analysis.position_errors(wires, "phantom-wires")
    assert errors["position_error_mm"] == pytest.approx(0)
    assert errors["spacing_error_mm"] == pytest.approx(0.69)


def test_gates_use_the_limits_of_the_plan():
    record = {"kind": "published", "source": "phantom", "angles": 11, "lateral_mm": 0.54 * 1.1,
              "axial_mm": 0.56 * 1.11, "cnr_db": 10.25, "position_error_mm": 0.29}
    quality = picmus_analysis.compare_with_published([record, {**record, "kind": "filtered"}])
    # Exactly 10 % passes, 11 % fails, and 1.00 dB passes
    assert [q["passed"] for q in quality] == [True, False, True]
    # 0.29 mm is just below one wavelength, the limit for the phantom, but not below half of it
    assert picmus_analysis.check_geometry([record])[0]["passed"]
    assert not picmus_analysis.check_geometry([{**record, "source": "simulated"}])[0]["passed"]
    # A width that could not be measured never passes
    lost = picmus_analysis.compare_with_published([{**record, "lateral_mm": float("nan")}])
    assert not lost[0]["passed"]


def test_noise_is_reliable_only_in_the_checked_range_and_if_both_methods_agree():
    # A noise check that was right within 0.5 dB up to 20 dB
    check = [{"depth_mm": 15.05, "known_snr_db": level, "neighbour": {"error_db": error}}
             for level, error in ((0.0, 0.2), (10.0, 0.5), (20.0, -0.4), (30.0, -2.0))]

    def judge(snr, second, records=check):
        return picmus_analysis.judge_noise(snr_row(15.05e-3, snr, second), records)

    good = judge(18.0, 15.5)
    assert good["reliable"] and good["method_error_db"] == 0.5 and good["trusted_up_to_db"] == 20
    # Relative errors of 5 % and 2 % add up to 5.4 %, or 0.23 dB
    assert good["standard_error_db"] == pytest.approx(0.238, abs=0.005)
    assert not judge(18.0, 14.5)["reliable"]  # the methods differ by 3.5 dB
    assert "lower bound" in judge(25.0, 25.0)["reasons"][0]  # above the trusted range
    assert not judge(-1.0, -1.0)["reliable"]  # below the lowest checked level
    assert not judge(18.0, 18.0, None)["reliable"]  # no check at all
