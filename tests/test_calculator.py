import pytest

from src.calculator import get_reimbursement


def test_get_reimbursement_paris():
    assert get_reimbursement(3, 6, "Paris") == 642


def test_get_reimbursement_other():
    assert get_reimbursement(3, 6, "Lyon") == 582


def test_get_reimbursement_93():
    assert get_reimbursement(3, 6, "Seine-Saint-Denis") == 642


def test_get_reimbursement_error():
    with pytest.raises(ValueError):
        get_reimbursement(-3, 6, "Paris")
