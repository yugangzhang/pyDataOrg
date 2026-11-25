"""Tests for the web app views.

These drive the real Streamlit pages through ``AppTest`` against a synthetic
project, so they do not depend on any data mount. A page that renders is not
the same as a page that works, so the interactions that matter — filtering,
selecting, running an analysis — are clicked through rather than just drawn.
"""

import numpy as np
import pytest

matplotlib = pytest.importorskip("matplotlib")
matplotlib.use("Agg")
AppTest = pytest.importorskip("streamlit.testing.v1").AppTest

from pathlib import Path  # noqa: E402

from pyDataOrg.core.schema import Measurement  # noqa: E402
from pyDataOrg.workbench import open_project  # noqa: E402

VIEWS = Path(__file__).resolve().parents[1] / "pyDataOrg" / "web_app" / "views"
HOME = VIEWS.parent / "Home.py"
WAVELENGTH = np.linspace(300.0, 900.0, 301)


PEAK_CENTRES = (520.0, 560.0)


@pytest.fixture
def workbench(tmp_path):
    """A two-sample project: a spectral series each, plus one TEM folder."""
    root = tmp_path / "P"
    (root / "MetaData").mkdir(parents=True)

    run = tmp_path / "mount" / "run"
    run.mkdir(parents=True)
    np.save(run / "axis_wavelength.npy", WAVELENGTH)

    for index, centre in enumerate(PEAK_CENTRES, start=1):
        band = np.exp(-0.5 * ((WAVELENGTH - centre) / 30.0) ** 2) + 0.1
        for t in range(0, 600, 60):
            np.save(run / f"run_b{index:02d}_t{t:05d}s.npy", band)

    tem = root / "TEMData" / "Sample000001"
    tem.mkdir(parents=True)
    from PIL import Image
    image = np.full((256, 256), 200.0)
    for row in range(40, 220, 40):
        for column in range(40, 220, 40):
            yy, xx = np.ogrid[:256, :256]
            image[(yy - row) ** 2 + (xx - column) ** 2 <= 100] = 60
    Image.fromarray(image.astype(np.uint8)).save(tem / "a.tif")

    project_wb = open_project(root, ingest=False, attach=True)
    project = project_wb.project

    for index, (sample_id, ratio) in enumerate(
            (("Sample000001", 6.0), ("Sample000002", 2.0)), start=1):
        sample = project.add_sample(sample_id)
        from pyDataOrg.core.schema import Stage
        sample.add_stage(Stage(
            stage_id="synthesis", run_id="run", batch_tag="b1", status="done",
            params={"conditions": {"temperature_C": ratio}},
        ))
        sample.add_stage(Stage(stage_id="catalysis", run_id="run",
                               batch_tag="auto", status="done", params={}))
        sample.add_measurement(Measurement(
            sample_id=sample_id, modality="uvvis", stage="catalysis",
            pattern=f"{run}/run_b{index:02d}_*.npy",
            aux={"wavelength_file": str(run / "axis_wavelength.npy")}))

    return project_wb


def page(name, workbench, **state):
    app = AppTest.from_file(str(VIEWS / name), default_timeout=300)
    app.session_state["org_workbench"] = workbench
    for key, value in state.items():
        app.session_state[key] = value
    return app


def _why(app):
    """The first exception's message, for a readable assertion failure.

    ``app.exception`` is an ElementList, which is empty rather than None when
    the page ran cleanly — so it must be tested for truthiness, never against
    None.
    """
    return app.exception[0].value if app.exception else "no exception"


def assert_clean(app, label=""):
    assert not app.exception, f"{label}: {_why(app)}"
    assert not app.error, f"{label}: {[e.value for e in app.error]}"


# ---------------------------------------------------------------------------
# Rendering
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("name", ["overview.py", "project.py", "explore.py",
                                  "visualize.py", "analyze.py", "compare.py"])
def test_view_renders(name, workbench):
    app = page(name, workbench)
    app.run()
    assert not app.exception, f"{name}: {_why(app)}"


@pytest.mark.parametrize("name", ["explore.py", "visualize.py", "analyze.py",
                                  "compare.py"])
def test_view_without_a_project_stops_politely(name):
    """A page with no project must say where to go, not throw."""
    app = AppTest.from_file(str(VIEWS / name), default_timeout=120)
    app.run()
    assert not app.exception, _why(app)
    assert any("Project" in item.value for item in app.info)


def test_navigation_entry_point_runs():
    app = AppTest.from_file(str(HOME), default_timeout=300)
    app.run()
    assert not app.exception, _why(app)
    assert [t.value for t in app.title] == ["🔬 pyDataOrg"]


# ---------------------------------------------------------------------------
# Explore
# ---------------------------------------------------------------------------

RATIO = "synthesis.conditions.temperature_C"


def test_numeric_filter_narrows_and_selects(workbench):
    app = page("explore.py", workbench, org_filters=[])
    app.run()
    app.selectbox(key="org_num_col").select(RATIO).run()
    app.slider(key="org_num_range").set_range(5.0, 6.0).run()
    [b for b in app.button if b.key == "org_add_num"][0].click().run()
    assert_clean(app, "filter")

    matched = [m for m in app.metric if "Matching" in m.label][0]
    assert matched.value == "1 of 2"

    [b for b in app.button if b.label == "Select these"][0].click().run()
    assert workbench.basket == ["Sample000001"]


def test_expression_filter_applies(workbench):
    app = page("explore.py", workbench, org_filters=[])
    app.run()
    app.radio(key="org_filter_kind").set_value("Expression").run()
    app.text_input(key="org_expr").set_value(f"`{RATIO}` < 3").run()
    [b for b in app.button if b.key == "org_add_expr"][0].click().run()
    assert_clean(app, "expression")
    assert [m for m in app.metric if "Matching" in m.label][0].value == "1 of 2"


def test_a_bad_expression_is_reported_not_raised(workbench):
    app = page("explore.py", workbench, org_filters=[])
    app.run()
    app.radio(key="org_filter_kind").set_value("Expression").run()
    app.text_input(key="org_expr").set_value("this is not pandas").run()
    [b for b in app.button if b.key == "org_add_expr"][0].click().run()
    assert not app.exception, _why(app)
    assert app.error                      # shown to the user
    assert app.session_state["org_filters"] == []   # and not accepted


def test_use_all_samples_clears_the_basket(workbench):
    workbench.select(["Sample000001"])
    app = page("explore.py", workbench, org_filters=[])
    app.run()
    [b for b in app.button if b.label == "Use all samples"][0].click().run()
    assert workbench.basket == []


# ---------------------------------------------------------------------------
# Analyze
# ---------------------------------------------------------------------------

def test_analysis_options_are_built_from_the_signature(workbench):
    """A new analysis gets a working form with no page change."""
    app = page("analyze.py", workbench)
    app.run()
    app.selectbox(key="org_analysis_key").select("peak_fit").run()
    assert_clean(app, "options")
    keys = {w.key for w in app.number_input} | {w.key for w in app.toggle}
    assert "org_opt_peak_fit_uvvis_n_peaks" in keys
    assert "org_opt_peak_fit_uvvis_min_r2" in keys
    # The text settings with fixed values are choices, not free text.
    shapes = app.selectbox(key="org_opt_peak_fit_uvvis_shape").options
    assert {"gaussian", "lorentzian", "pseudo_voigt"} <= set(shapes)


def test_analyze_offers_technique_sample_and_curve(workbench):
    """What to analyse is chosen on the page, not left to the analysis."""
    app = page("analyze.py", workbench)
    app.run()
    app.selectbox(key="org_analysis_key").select("peak_fit").run()
    assert_clean(app, "choices")
    assert app.selectbox(key="org_analysis_tech_peak_fit").options == ["UV-Vis"]
    assert app.selectbox(key="org_analysis_sample_uvvis").options == [
        "Sample000001", "Sample000002"]
    # Ten frames: which one is a choice, starting from the analysis' default.
    curve = app.selectbox(key="org_analysis_curve_peak_fit_uvvis")
    assert curve.value == "last_decile"
    curve.select("number").run()
    slider = app.slider(key="org_analysis_curve_n_peak_fit_uvvis")
    assert (slider.min, slider.max, slider.value) == (0, 9, 9)
    slider.set_value(2).run()
    app.button(key="org_run_single").click().run()
    assert_clean(app, "curve 2")
    result = app.session_state["org_last_result"]
    assert result.ok, result.message
    assert result.diagnostics["curve_source"].startswith("frame 2 of 10")


def test_kept_results_are_not_offered_as_data_to_analyse(workbench):
    """A kept result is linked as a measurement too; to an analysis of data
    it is an output, and listing it first left the page on a result file."""
    workbench.run("peak_fit", "Sample000001", link=True, verbose=False)
    app = page("analyze.py", workbench)
    app.run()
    app.selectbox(key="org_analysis_key").select("curve_metrics").run()
    assert_clean(app, "kept result")
    assert app.selectbox(key="org_analysis_tech_curve_metrics").options == [
        "UV-Vis"]
    assert not any("No preview" in c.value for c in app.caption)


def test_analyze_previews_the_curve_it_will_fit(workbench):
    app = page("analyze.py", workbench)
    app.run()
    app.selectbox(key="org_analysis_key").select("peak_fit").run()
    assert_clean(app, "preview")
    assert not any("No preview" in c.value for c in app.caption)
    assert app.get("imgs"), "the curve to be fitted is drawn before the run"


def test_single_run_reports_the_fitted_peak(workbench):
    app = page("analyze.py", workbench)
    app.run()
    app.selectbox(key="org_analysis_key").select("peak_fit").run()
    [b for b in app.button if b.label == "Run"][0].click().run()
    assert_clean(app, "single run")

    result = app.session_state["org_last_result"]
    assert result.ok, result.message
    assert result.values["peak1_center"] == pytest.approx(PEAK_CENTRES[0], abs=1.0)
    assert app.metric


def test_single_run_does_not_write_by_default(workbench):
    app = page("analyze.py", workbench)
    app.run()
    app.selectbox(key="org_analysis_key").select("peak_fit").run()
    [b for b in app.button if b.label == "Run"][0].click().run()
    assert workbench.project.get_sample("Sample000001").derived == {}


def test_batch_writes_derived_values(workbench):
    app = page("analyze.py", workbench)
    app.run()
    app.selectbox(key="org_analysis_key").select("peak_fit").run()
    [b for b in app.button if b.label == "Run batch"][0].click().run()
    assert_clean(app, "batch")

    frame = app.session_state["org_batch_peak_fit"]
    assert len(frame) == 2 and int(frame["ok"].sum()) == 2
    assert workbench.project.get_sample("Sample000001").get_derived(
        "uvvis_peak1_center") == pytest.approx(PEAK_CENTRES[0], abs=1.0)


def test_batch_surfaces_failures(workbench):
    """An unreadable measurement must appear in the table, not vanish."""
    workbench.project.get_sample("Sample000002").add_measurement(Measurement(
        sample_id="Sample000002", modality="uvvis", stage="catalysis",
        role="broken", pattern="/nowhere/*.npy"))

    app = page("analyze.py", workbench)
    app.run()
    app.selectbox(key="org_analysis_key").select("peak_fit").run()
    [b for b in app.button if b.label == "Run batch"][0].click().run()

    assert not app.exception, _why(app)
    frame = app.session_state["org_batch_peak_fit"]
    assert len(frame) == 3 and int(frame["ok"].sum()) == 2
    assert app.warning


# ---------------------------------------------------------------------------
# Visualize
# ---------------------------------------------------------------------------

def test_visualize_groups_follow_the_registry(workbench):
    """Tabs come from the data present, not a hard-coded list."""
    app = page("visualize.py", workbench)
    app.run()
    assert_clean(app, "visualize")
    keys = {s.key for s in app.selectbox}
    assert "org_curve_modality" in keys     # uvvis -> curve group
    assert "org_image_modality" in keys     # tem   -> image group


def test_curve_detail_mode_draws(workbench):
    app = page("visualize.py", workbench)
    app.run()
    app.radio(key="org_curve_mode").set_value("One sample in detail").run()
    assert_clean(app, "curve detail")


def test_curves_open_on_one_sample_in_detail(workbench):
    app = page("visualize.py", workbench)
    app.run()
    assert app.radio(key="org_curve_mode").value == "One sample in detail"
    app.radio(key="org_curve_mode").set_value("Compare samples").run()
    assert_clean(app, "compare samples")


def test_segmentation_runs_from_the_image_tab(workbench):
    app = page("visualize.py", workbench)
    app.run()
    buttons = [b for b in app.button if b.key == "org_seg_run"]
    assert buttons, "segmentation control missing for a microscopy modality"
    buttons[0].click().run()
    assert_clean(app, "segmentation")


# ---------------------------------------------------------------------------
# Compare
# ---------------------------------------------------------------------------

def test_compare_asks_for_an_analysis_first(workbench):
    app = page("compare.py", workbench)
    app.run()
    assert not app.exception, _why(app)
    assert any("Analyze" in item.value for item in app.info)


def test_compare_plots_once_derived_values_exist(workbench):
    from pyDataOrg import analysis

    analysis.batch(workbench.project, "peak_fit")
    app = page("compare.py", workbench)
    app.run()
    assert_clean(app, "compare")
    assert {s.key for s in app.selectbox} >= {"org_cmp_x", "org_cmp_y"}


def test_compare_says_so_when_every_group_has_one_sample(workbench):
    """One sample per group makes the two effects arithmetically inseparable."""
    from pyDataOrg import analysis

    analysis.batch(workbench.project, "peak_fit")
    for sample_id, tag in (("Sample000001", "batch_a"), ("Sample000002", "batch_b")):
        workbench.project.get_sample(sample_id).stage("synthesis").batch_tag = tag

    app = page("compare.py", workbench)
    app.run()
    assert not app.exception, _why(app)
    assert any("cannot be told apart" in item.value for item in app.info)
    assert not any("confounded" in w.value for w in app.warning)


def test_compare_warns_when_groups_separate_more_than_the_x_axis(tmp_path):
    """Between-group spread beating within-group spread is the confound signal."""
    from pyDataOrg.core.schema import Sample, Stage

    workbench = open_project(tmp_path / "C", ingest=False, attach=False)
    project = workbench.project

    # Two batches of two. The measured value tracks the batch, not x.
    for sample_id, ratio, tag, k in (
        ("S1", 2.0, "batch_a", 520.0), ("S2", 8.0, "batch_a", 521.0),
        ("S3", 2.0, "batch_b", 560.0), ("S4", 8.0, "batch_b", 561.0),
    ):
        sample = project.add_sample(Sample(sample_id=sample_id))
        sample.add_stage(Stage(
            stage_id="synthesis", batch_tag=tag, status="done",
            params={"conditions": {"temperature_C": ratio}}))
        sample.set_derived("peak1_center", k, unit="nm", analysis="peak_fit")

    app = page("compare.py", workbench)
    app.run()
    assert not app.exception, _why(app)
    assert any("confounded" in w.value for w in app.warning)


# ---------------------------------------------------------------------------
# Linking data from anywhere
# ---------------------------------------------------------------------------

def test_link_section_attaches_a_folder_outside_the_project(workbench, tmp_path):
    """The whole point: the data is not under the root and does not move."""
    elsewhere = tmp_path / "elsewhere" / "scope"
    elsewhere.mkdir(parents=True)
    for name in ("a.dat", "b.dat"):
        (elsewhere / name).write_text("1 2\n3 4\n")

    app = page("project.py", workbench)
    app.run()
    assert not app.exception, _why(app)

    app.selectbox(key="org_link_sample").select("Sample000002").run()
    app.selectbox(key="org_link_modality").select("waxs1d").run()
    app.text_input(key="org_link_folder_path").set_value(str(elsewhere)).run()
    [b for b in app.button if b.label == "🔗 Link"][0].click().run()
    assert_clean(app, "link")

    measurement = workbench.measurement("Sample000002", modality="waxs1d")
    assert len(measurement.paths) == 2
    assert measurement.paths[0].startswith(str(elsewhere))
    # Recorded as given, with the mount named rather than the record rewritten.
    assert workbench.project.config.path_aliases


def test_link_section_refuses_an_empty_folder_without_crashing(workbench,
                                                               tmp_path):
    empty = tmp_path / "empty"
    empty.mkdir()

    app = page("project.py", workbench)
    app.run()
    app.text_input(key="org_link_folder_path").set_value(str(empty)).run()
    [b for b in app.button if b.label == "🔗 Link"][0].click().run()
    assert not app.exception, _why(app)
    assert app.error


# ---------------------------------------------------------------------------
# Creating, revising and exporting an organizer from the GUI
# ---------------------------------------------------------------------------

def _editor_state(edited=None, added=None, deleted=None):
    """The payload Streamlit's data editor keeps in session state."""
    return {"edited_rows": edited or {}, "added_rows": added or [],
            "deleted_rows": deleted or []}


def test_an_organizer_saved_by_a_notebook_opens_in_the_gui(tmp_path):
    """The two halves are one object, so this has to hold or nothing does."""
    from pyDataOrg import new_organizer

    source = tmp_path / "data"
    source.mkdir()
    (source / "scan.dat").write_text("1 2\n3 4\n")

    made = new_organizer(tmp_path / "FromNotebook", name="from a notebook")
    made.link("S01", "waxs1d", str(source / "scan.dat"))
    made.set_params("S01", au_fraction=0.55)
    made.save()

    app = AppTest.from_file(str(VIEWS / "project.py"), default_timeout=300)
    app.run()
    app.text_input(key="org_project_root_path").set_value(
        str(tmp_path / "FromNotebook")).run()
    [b for b in app.button if b.label == "Open project"][0].click().run()
    assert not app.exception, _why(app)

    reopened = app.session_state["org_workbench"]
    assert reopened.project.config.name == "from a notebook"
    assert reopened.project.sample_ids() == ["S01"]
    assert reopened["S01"].stage("synthesis").params["au_fraction"] == 0.55
    assert len(reopened.measurement("S01", modality="waxs1d").resolve(
        reopened.resolver)) == 1


def test_create_makes_an_empty_organizer_to_link_into(tmp_path):
    app = AppTest.from_file(str(VIEWS / "project.py"), default_timeout=300)
    app.run()
    app.radio(key="org_open_mode").set_value("Nothing yet").run()
    app.text_input(key="org_project_root_path").set_value(
        str(tmp_path / "Fresh")).run()
    app.text_input(key="org_new_name").set_value("fresh study").run()
    [b for b in app.button if b.label == "Create organizer"][0].click().run()
    assert not app.exception, _why(app)

    made = app.session_state["org_workbench"]
    assert made.project.config.name == "fresh study"
    assert len(made.project) == 0


def test_create_refuses_to_overwrite_an_existing_organizer(tmp_path, workbench):
    workbench.save()
    app = AppTest.from_file(str(VIEWS / "project.py"), default_timeout=300)
    app.run()
    app.radio(key="org_open_mode").set_value("Nothing yet").run()
    app.text_input(key="org_project_root_path").set_value(
        str(workbench.project.root)).run()
    [b for b in app.button if b.label == "Create organizer"][0].click().run()
    assert not app.exception, _why(app)
    assert any("already holds" in e.value for e in app.error)


def test_parameter_grid_edits_adds_and_removes_samples(workbench):
    app = page("project.py", workbench)
    app.run()
    assert not app.exception, _why(app)
    app.selectbox(key="org_param_stage").select("synthesis").run()

    app.session_state["org_param_editor"] = _editor_state(
        edited={0: {"conditions.temperature_C": 11.0}},
        added=[{"sample_id": "Sample000003", "conditions.temperature_C": 3.0}],
    )
    [b for b in app.button if b.label == "Apply changes"][0].click().run()
    assert_clean(app, "parameter grid")

    project = workbench.project
    assert project.sample_ids() == ["Sample000001", "Sample000002",
                                    "Sample000003"]
    assert project.get_sample("Sample000001").stage(
        "synthesis").params["conditions"]["temperature_C"] == 11.0
    # A new sample has parameters and no data, which is a valid state: a
    # synthesis that failed is a result.
    assert project.get_sample("Sample000003").measurements == []
    assert "synthesis.conditions.temperature_C" in workbench.table().columns


def test_deleting_a_grid_row_forgets_the_sample_and_its_links(workbench):
    app = page("project.py", workbench)
    app.run()
    app.session_state["org_param_editor"] = _editor_state(deleted=[1])
    [b for b in app.button if b.label == "Apply changes"][0].click().run()
    assert_clean(app, "delete row")
    assert workbench.project.sample_ids() == ["Sample000001"]


def test_a_new_parameter_column_can_be_added_and_filled(workbench):
    app = page("project.py", workbench)
    app.run()
    app.selectbox(key="org_param_stage").select("synthesis").run()
    app.text_input(key="org_param_newcol").set_value("au_fraction").run()
    app.session_state["org_param_editor"] = _editor_state(
        edited={0: {"au_fraction": 0.55}})
    [b for b in app.button if b.label == "Apply changes"][0].click().run()
    assert_clean(app, "new column")
    assert workbench.project.get_sample("Sample000001").stage(
        "synthesis").params["au_fraction"] == 0.55


def test_the_page_offers_the_three_exports(workbench, tmp_path):
    """Downloads cannot be clicked in AppTest, so check they are offered."""
    elsewhere = tmp_path / "scope"
    elsewhere.mkdir()
    (elsewhere / "a.dat").write_text("1 2\n")
    workbench.link("Sample000001", "waxs1d", str(elsewhere / "a.dat"))

    app = page("project.py", workbench)
    app.run()
    assert not app.exception, _why(app)

    labels = [str(getattr(b, "label", "")) for b in app.get("download_button")]
    assert any("Links (CSV)" in label for label in labels)
    assert any("Sample table (CSV)" in label for label in labels)
    assert any("Store (JSON)" in label for label in labels)


def test_the_default_stage_is_the_one_carrying_parameters(workbench):
    """A project whose stages sort badly must not open on a blank grid."""
    app = page("project.py", workbench)
    app.run()
    assert app.selectbox(key="org_param_stage").value == "synthesis"


def test_the_gui_alone_can_build_what_the_notebook_builds(tmp_path):
    """Notebook 06 in buttons: create, link, describe, save, reopen.

    The claim is that the GUI is not a viewer bolted onto a notebook API —
    someone who never opens Python can produce the same organizer. If this
    passes, that is true end to end.
    """
    data = tmp_path / "mount" / "beamline"
    data.mkdir(parents=True)
    for sample in ("S01", "S02"):
        folder = data / sample
        folder.mkdir()
        for name in ("scan_a.dat", "scan_b.dat"):
            (folder / name).write_text("1 2\n3 4\n")

    root = tmp_path / "Study"

    # 1. Create an empty organizer.
    app = AppTest.from_file(str(VIEWS / "project.py"), default_timeout=300)
    app.run()
    app.radio(key="org_open_mode").set_value("Nothing yet").run()
    app.text_input(key="org_project_root_path").set_value(str(root)).run()
    app.text_input(key="org_new_name").set_value("gui study").run()
    [b for b in app.button if b.label == "Create organizer"][0].click().run()
    built = app.session_state["org_workbench"]

    # 2. Link data that lives on another mount, one sample at a time.
    for sample in ("S01", "S02"):
        app = page("project.py", built)
        app.run()
        app.selectbox(key="org_link_sample").select("➕ new sample…").run()
        app.text_input(key="org_link_new_id").set_value(sample).run()
        app.selectbox(key="org_link_modality").select("waxs1d").run()
        app.text_input(key="org_link_folder_path").set_value(
            str(data / sample)).run()
        [b for b in app.button if b.label == "🔗 Link"][0].click().run()
        assert_clean(app, f"link {sample}")

    assert sorted(built.project.sample_ids()) == ["S01", "S02"]
    assert len(built.measurement("S01", modality="waxs1d").paths) == 2

    # 3. Give the samples something to filter on.
    app = page("project.py", built)
    app.run()
    app.text_input(key="org_param_newcol").set_value("au_fraction").run()
    app.session_state["org_param_editor"] = _editor_state(
        edited={0: {"au_fraction": 0.0}, 1: {"au_fraction": 1.0}})
    [b for b in app.button if b.label == "Apply changes"][0].click().run()
    assert_clean(app, "parameters")
    assert built.filter("`synthesis.au_fraction` > 0.5") == ["S02"]
    built.clear()

    # 4. Save, and reopen it from scratch.
    app = page("project.py", built)
    app.run()
    [b for b in app.button if b.label == "💾 Save project"][0].click().run()
    assert_clean(app, "save")

    app = AppTest.from_file(str(VIEWS / "project.py"), default_timeout=300)
    app.run()
    app.text_input(key="org_project_root_path").set_value(str(root)).run()
    [b for b in app.button if b.label == "Open project"][0].click().run()
    reopened = app.session_state["org_workbench"]

    assert reopened.project.config.name == "gui study"
    assert sorted(reopened.project.sample_ids()) == ["S01", "S02"]
    assert reopened["S02"].stage("synthesis").params["au_fraction"] == 1.0
    assert reopened.project.availability()["n_unresolved"] == 0
    # The data never moved into the project.
    assert not (root / "WAXSData").exists()


def test_the_gui_opens_a_json_organizer_a_notebook_wrote(tmp_path):
    """The two halves are one object whichever shape the store takes."""
    from pyDataOrg import Organizer

    source = tmp_path / "rig"
    source.mkdir()
    (source / "scan.dat").write_text("1 2\n3 4\n")

    made = Organizer(tmp_path / "lab.json", name="from a notebook")
    made.ingest(synthesis={"S01": {"sample_id": "S01",
                                   "conditions": {"temperature_C": 90.0}}})
    made.link("S01", "waxs1d", str(source / "scan.dat"))
    made.save()

    app = AppTest.from_file(str(VIEWS / "project.py"), default_timeout=300)
    app.run()
    app.text_input(key="org_project_root_path").set_value(
        str(tmp_path / "lab.json")).run()
    [b for b in app.button if b.label == "Open organizer"][0].click().run()
    assert not app.exception, _why(app)

    reopened = app.session_state["org_workbench"]
    assert reopened.project.config.name == "from a notebook"
    assert reopened.project.sample_ids() == ["S01"]
    assert reopened.project.single_file
    assert reopened.project.availability()["n_unresolved"] == 0


def test_the_project_page_starts_at_the_demo_organizer():
    """Nothing open: the path offered is the demo.json the Demo page saves."""
    from pyDataOrg.core.pathmap import display_path
    from pyDataOrg.demo import demo_root

    app = AppTest.from_file(str(VIEWS / "project.py"), default_timeout=300)
    app.run()
    assert not app.exception, _why(app)
    assert app.text_input(key="org_project_root_path").value == display_path(
        demo_root("Demo") / "demo.json")


def test_a_missing_json_is_not_opened_as_a_new_one(tmp_path):
    """Opening must not quietly create: that is what *Nothing yet* is for."""
    app = AppTest.from_file(str(VIEWS / "project.py"), default_timeout=300)
    app.run()
    app.text_input(key="org_project_root_path").set_value(
        str(tmp_path / "absent.json")).run()
    assert not app.exception, _why(app)
    button = [b for b in app.button if b.label == "Open organizer"][0]
    assert button.disabled
    assert any("Demo" in i.value for i in app.info)
    assert not (tmp_path / "absent.json").exists()


def test_structure_follows_the_open_organizer(tmp_path):
    """Opened on Project, the .json is where Structure starts — and a newly
    opened one moves it."""
    from pyDataOrg import Organizer

    first = Organizer(tmp_path / "a" / "first.json")
    first.save()
    second = Organizer(tmp_path / "b" / "second.json")
    second.save()

    app = AppTest.from_file(str(VIEWS / "structure.py"), default_timeout=300)
    app.session_state["org_workbench"] = first
    app.run()
    assert not app.exception, _why(app)
    assert app.session_state["org_structure_address"] == str(
        tmp_path / "a" / "first.json")
    assert any(b.label == "🗃️ first.json" for b in app.button)

    app.session_state["org_workbench"] = second
    app.run()
    assert app.session_state["org_structure_address"] == str(
        tmp_path / "b" / "second.json")


def test_creating_a_json_organizer_from_the_gui(tmp_path):
    app = AppTest.from_file(str(VIEWS / "project.py"), default_timeout=300)
    app.run()
    app.radio(key="org_open_mode").set_value("Nothing yet").run()
    app.text_input(key="org_project_root_path").set_value(
        str(tmp_path / "fresh.json")).run()
    app.text_input(key="org_new_name").set_value("fresh").run()
    [b for b in app.button if b.label == "Create organizer"][0].click().run()
    assert not app.exception, _why(app)

    made = app.session_state["org_workbench"]
    assert made.project.single_file
    assert made.project.store_path.name == "fresh.json"


def test_creating_over_an_existing_json_is_refused(tmp_path):
    from pyDataOrg import Organizer

    Organizer(tmp_path / "taken.json").save()

    app = AppTest.from_file(str(VIEWS / "project.py"), default_timeout=300)
    app.run()
    app.radio(key="org_open_mode").set_value("Nothing yet").run()
    app.text_input(key="org_project_root_path").set_value(
        str(tmp_path / "taken.json")).run()
    [b for b in app.button if b.label == "Create organizer"][0].click().run()
    assert not app.exception, _why(app)
    assert any("already exists" in e.value for e in app.error)


# ---------------------------------------------------------------------------
# Components shared with other packages' pages
# ---------------------------------------------------------------------------

def _settings_script():
    import streamlit as st

    from pyDataOrg.web_app.components.settings_form import settings_form

    st.session_state["chosen"] = settings_form(
        "peak_fit", "form", {"n_peaks": 2, "x_range": [400, 700]},
        choices={"shape": ("gaussian", "lorentzian")})


def test_the_settings_form_starts_from_the_settings_given():
    app = AppTest.from_function(_settings_script, default_timeout=60)
    app.run()
    assert not app.exception, _why(app)
    chosen = app.session_state["chosen"]
    assert chosen["n_peaks"] == 2 and chosen["x_range"] == (400, 700)
    assert chosen["min_r2"] == 0.9                     # the analysis' default
    assert app.selectbox(key="form_shape").options == ["gaussian", "lorentzian"]

    app.text_input(key="form_x_range").set_value("450, 650.5").run()
    assert app.session_state["chosen"]["x_range"] == (450, 650.5)
    app.text_input(key="form_x_range").set_value("").run()     # may be None
    assert app.session_state["chosen"]["x_range"] is None
    app.text_input(key="form_x_range").set_value("wide").run()
    assert not app.exception, _why(app)


def _series_script():
    import streamlit as st

    from pyDataOrg.web_app.components.plot_controls import series_controls

    st.session_state["style"] = series_controls("s", 100, spacing="log",
                                                count=5, xlim=(350, 900))


def test_the_series_controls_pick_the_rows_to_draw():
    app = AppTest.from_function(_series_script, default_timeout=60)
    app.run()
    assert not app.exception, _why(app)
    style = app.session_state["style"]
    assert style.rows == (0, 1, 3, 9, 31, 99)
    assert style.plot_options["xlim"] == (350.0, 900.0)

    app.selectbox(key="s_spacing").set_value("listed").run()
    app.text_input(key="s_rows").set_value("0, -1").run()
    assert app.session_state["style"].rows == (0, -1)


def _titled_series_script():
    import streamlit as st

    from pyDataOrg.web_app.components.plot_controls import series_controls

    sample = st.selectbox("Sample", ["A", "B"], key="sample")
    st.session_state["style"] = series_controls("s", 10, title=sample)


def test_the_series_title_follows_the_sample():
    app = AppTest.from_function(_titled_series_script, default_timeout=60)
    app.run()
    assert app.session_state["style"].title == "A"
    app.selectbox(key="sample").set_value("B").run()
    assert app.session_state["style"].title == "B"

    app.text_input(key="s_title").set_value("mine").run()      # typed: kept
    app.selectbox(key="s_cmap").set_value("viridis").run()
    assert app.session_state["style"].title == "mine"
    app.selectbox(key="sample").set_value("A").run()           # until the next
    assert not app.exception, _why(app)
    assert app.session_state["style"].title == "A"


# ---------------------------------------------------------------------------
# Plugins: the general app is pyDataOrg alone
# ---------------------------------------------------------------------------

def test_a_plugin_runs_as_the_app(tmp_path, monkeypatch):
    from pyDataOrg import plugins

    view = tmp_path / "welcome.py"
    view.write_text("import streamlit as st\nst.title('Plugin home')\n")
    monkeypatch.setattr(plugins, "PLUGINS", {})
    monkeypatch.setattr(plugins, "_LOADED", True)
    seen = []
    plugins.register_plugin(plugins.Plugin(
        "testproj", title="Test project", icon="⚗️",
        pages=[plugins.Page(view, "Welcome", "⚗️", default=True)],
        on_page=lambda: seen.append(1)))
    monkeypatch.setenv("PYDATAORG_APP", "testproj")
    app = AppTest.from_file(str(HOME), default_timeout=300)
    app.run()
    assert not app.exception, _why(app)
    assert [t.value for t in app.title] == ["Plugin home"]
    assert seen


def test_the_general_app_loads_no_plugin(monkeypatch):
    """An installed project package shows only when it is the app."""
    from pyDataOrg import plugins

    loaded = []
    monkeypatch.setattr(plugins, "load_plugins",
                        lambda *a, **k: loaded.append(1) or {})
    monkeypatch.delenv("PYDATAORG_APP", raising=False)
    app = AppTest.from_file(str(HOME), default_timeout=300)
    app.run()
    assert not app.exception, _why(app)
    assert [t.value for t in app.title] == ["🔬 pyDataOrg"]
    assert not loaded


# ---------------------------------------------------------------------------
# Ask AI (the general app's own page)
# ---------------------------------------------------------------------------

def test_ask_is_off_behind_a_password_and_says_how_to_turn_it_on(workbench,
                                                                  monkeypatch):
    monkeypatch.delenv("PYDATAORG_ASK", raising=False)
    monkeypatch.setenv("PYDATAORG_PASSWORD_HASH", "x")
    app = page("ask.py", workbench)
    app.run()
    assert_clean(app, "ask off")
    assert any("--ask" in item.value for item in app.info)


def test_ask_answers_from_the_open_project(workbench, monkeypatch):
    import sys

    from pyDataOrg import ask

    monkeypatch.setenv("PYDATAORG_ASK", "1")
    fake = ask.Backend("command:fake", "fake", (sys.executable, "-c",
                       "import sys; t = sys.stdin.read(); "
                       "print('saw it' if 'The open project' in t "
                       "and 'Full records of Sample000002' in t else 'no')"))
    app = page("ask.py", workbench, org_ask_backends=[fake])
    app.run()
    assert_clean(app, "ask on")
    app.chat_input[0].set_value("What is Sample000002?").run()
    assert_clean(app, "ask answered")
    assert any("saw it" in item.value for item in app.markdown)
