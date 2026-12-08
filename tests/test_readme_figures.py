"""scripts/readme_figures.py's charts from the run records: M2b's two
(docs/m2b-store-and-size.md, S15) and the README's opening one. Each draws in
both themes from m2b_results' numbers, its alt text holds those numbers, and
nothing is drawn until the records are in."""
import pytest

pytest.importorskip("matplotlib")


def spread(mean, low, high, n=None):
    return {"mean": mean, "low": low, "high": high, **({"n": n} if n else {})}


@pytest.fixture
def figures(load_script):
    return load_script("readme_figures")


def chart_data(rf) -> dict:
    """chart_data's shape, with M2b S14's v2 numbers for two tags."""
    m1, m2, m2b = rf.MILESTONES
    return {"tags": {"every expiry": {m1: spread(25, 20, 30, 68), m2: spread(48.67, 46, 51, 68),
                                      m2b: spread(64, 62, 65, 68)},
                     "sideways": {m1: spread(0, 0, 0, 10), m2: spread(6.33, 5, 8, 10), m2b: spread(9.33, 9, 10, 10)}},
            "listed": {"curved": {m1: "0/1", m2: "0/1", m2b: "1/1"}},
            "points": {name: {"found": spread(40 + k, 38 + k, 42 + k, 68), "precision": spread(0.9 - k / 50, 0.85, 0.95)}
                       for k, name in enumerate(rf.POINT_STYLE)}}


def test_both_m2b_charts_draw_in_both_themes_and_say_their_numbers(figures, tmp_path):
    import matplotlib.pyplot as plt
    data = chart_data(figures)
    for theme in figures.THEMES:
        for chart in (figures.by_tag_chart, figures.found_precision_chart):
            fig = chart(data, theme)
            fig.savefig(tmp_path / f"{chart.__name__}_{theme}.png")
            assert fig.get_facecolor()[:3] == pytest.approx(plt.matplotlib.colors.to_rgb(figures.THEMES[theme]["surface"]))
            plt.close(fig)
    assert len(list(tmp_path.glob("*.png"))) == 4
    texts = figures.alt_texts(data)
    assert "every expiry M1 25/68, M2 48.7/68, M2b 64/68; sideways M1 0/10, M2 6.3/10, M2b 9.3/10." in \
        texts["m2b_v2_by_tag"]
    assert "The curved group has one or two expiries and isn't charted (M1 0/1, M2 0/1, M2b 1/1)." in \
        texts["m2b_v2_by_tag"]
    assert "n1280-ft, the M2b detector's arm 43/68 at 0.840" in texts["m2b_v2_found_precision"]


def progress_data() -> dict:
    """progress_data's shape, with M2b S14's numbers."""
    def entry(found, low, high, n, false_boxes):
        return {"found": found, "low": low, "high": high, "n": n, "false_boxes": false_boxes}

    return {"M1": {"store": entry(20, 20, 30, 68, 0.0202), "public": entry(637, 637, 651, 665, 0.0135)},
            "M2": {"store": entry(46, 46, 51, 68, 0.1717), "public": entry(662, 662, 663, 665, 0.0135)},
            "M2b": {"store": entry(65, 62, 65, 68, 0.596), "public": entry(664, 663, 664, 665, 0.1248)}}


def test_the_opening_chart_draws_in_both_themes_with_a_count_on_every_dot(figures, tmp_path):
    import matplotlib.pyplot as plt
    for theme in figures.THEMES:
        fig = figures.progress_chart(progress_data(), theme)
        fig.savefig(tmp_path / f"{theme}.png")
        said = [t.get_text() for t in fig.findobj(plt.Text)]
        assert {"20 of 68", "46 of 68", "65 of 68", "637 of 665", "662 of 665", "664 of 665"} <= set(said)
        assert "From 20 to 65 of 68 store expiry dates found" in said        # the title reads the data too
        assert fig.get_facecolor()[:3] == pytest.approx(plt.matplotlib.colors.to_rgb(figures.THEMES[theme]["surface"]))
        plt.close(fig)
    assert len(list(tmp_path.glob("*.png"))) == 2


def test_the_opening_charts_alt_text_holds_its_counts_the_seed_ranges_and_the_price(figures):
    text = figures.progress_alt(progress_data())
    assert "On store photos: M1 20 of 68, M2 46 of 68, M2b 65 of 68." in text
    assert "On the public ExpDate test: M1 637 of 665, M2 662 of 665, M2b 664 of 665." in text
    assert "20 to 30 for M1, 46 to 51 for M2, 62 to 65 for M2b" in text
    assert "0.02, 0.17 and 0.60 false boxes a store photo" in text


@pytest.mark.parametrize("missing", ["chart_data", "progress_data"])
def test_the_m2b_charts_wait_for_the_records(figures, tmp_path, monkeypatch, capsys, missing):
    monkeypatch.setattr(figures, "OUT", tmp_path)
    monkeypatch.setattr(figures.m2b_results, "chart_data", lambda: chart_data(figures))
    monkeypatch.setattr(figures.m2b_results, "progress_data", progress_data)
    monkeypatch.setattr(figures.m2b_results, missing, lambda: None)
    figures.m2b_charts()
    assert "not drawn" in capsys.readouterr().out and not list(tmp_path.iterdir())


def test_the_ordinal_ramp_runs_by_milestone_and_flips_in_dark(figures):
    light, dark = figures.ORDINAL["light"], figures.ORDINAL["dark"]
    assert light == tuple(reversed(dark)) and len(light) == len(figures.MILESTONES) == 3
