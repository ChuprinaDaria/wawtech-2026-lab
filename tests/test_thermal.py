"""Project 3 on real boxes: where the formula agrees with the thermal frames and where it does not."""
import statistics as st

from check_thermal import cars, main, parse_name, ratios


def test_parse_name():
    assert parse_name("1_130_60_0_05651") == dict(night=True, height=130, angle=60, ona=30, weather=0, number=5651)
    assert parse_name("0_60_90_0_00012")["ona"] == 0  # 90 in the name is straight down


def test_looking_down_the_car_is_the_same_size_everywhere_in_the_frame():
    """That is how we know 90 means straight down: no near edge and no far edge."""
    down = [r for r in cars() if r["angle"] == 90 and r["date"] == "2021-01-21" and r["height"] == 100]
    assert len(down) > 20
    assert max(r["predicted"] for r in down) == min(r["predicted"] for r in down)


def test_the_formula_agrees_with_one_flight_day_and_not_with_the_rest():
    down = [r for r in cars() if r["angle"] >= 80]
    by_date = {date: ratio for date, (ratio, _, _) in ratios(down, lambda r: r["date"]).items()}
    assert 0.9 < by_date.pop("2021-01-16") < 1.1
    assert len(by_date) >= 4 and all(1.3 < ratio < 1.75 for ratio in by_date.values()), by_date


def test_a_plain_box_is_wider_than_the_car():
    down = [r for r in cars() if r["angle"] >= 80]
    assert st.median(r["plain"] for r in down) > 1.3 * st.median(r["short"] for r in down)


def test_the_report_prints(capsys):
    main([])
    out = capsys.readouterr().out
    assert "2021-01-16" in out and "ratio" in out
