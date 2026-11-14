import pytest

from bif.reproduce.criterion import (
    PaperValue,
    load_reference,
    mnist_ref,
    status,
    table1_ref,
    table2_ref,
    tolerance,
)


def test_reference_values() -> None:
    data = load_reference()
    syn3 = table1_ref(data, "nonlinear_additive", "inst-samp")
    assert syn3.value == pytest.approx(0.936)
    assert syn3.sigma == pytest.approx(0.107)
    assert table2_ref(data, "adult_short", "local", 5).value == pytest.approx(0.823)
    k1 = mnist_ref(data, 1)
    assert k1.value == pytest.approx(0.788)
    assert k1.sigma == pytest.approx(0.038)
    # every table-1 row of the paper is present (no global for syn4-6)
    assert set(data["table1"]["syn4"]) == {"inst-samp", "inst-pe"}
    assert set(data["table1"]["xor"]) == {"global", "inst-samp", "inst-pe"}


def test_sigma_zero_uses_threshold() -> None:
    ref = PaperValue(1.0, 0.0, "Tab.1 Syn1")
    assert tolerance(0.0, "mcc") == 0.02
    assert status(0.985, ref, "mcc") == "ZGODNE"


def test_below_paper_is_roznica() -> None:
    assert status(0.70, PaperValue(1.0, 0.0, "Tab.1 Syn1"), "mcc") == "ROZNICA"


def test_above_paper_is_lepsze() -> None:
    ref = PaperValue(0.765, 0.0588, "Tab.2 Adult Global k=3")
    assert status(0.90, ref, "acc") == "LEPSZE"
    assert status(0.80, ref, "acc") == "ZGODNE"  # within 2 * sigma


def test_missing_sigma_and_missing_mean() -> None:
    ref = PaperValue(0.5, None, "no sigma")
    assert tolerance(None, "acc") == 0.01
    assert status(0.505, ref, "acc") == "ZGODNE"
    assert status(0.48, ref, "acc") == "ROZNICA"
    assert status(None, ref, "acc") == "BRAK"
