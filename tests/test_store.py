"""Business rules: these must hold no matter what the LLM says."""

from app import store


def test_get_order_found_and_not_found():
    assert store.get_order(1044)["product_name"] == "Smart Watch"
    assert store.get_order(9999)["found"] is False


def test_damaged_item_within_window_is_eligible_with_timeline():
    result = store.check_return_eligibility(1042, "damaged")
    assert result["eligible"] is True
    assert result["refund_amount_bdt"] == 2500
    assert result["refund_timeline"] == "within 3 business days after approval"


def test_outside_return_window_is_refused():
    result = store.check_return_eligibility(1043, "damaged")
    assert result["eligible"] is False
    assert "7 days" in result["explanation"]


def test_groceries_cannot_be_returned_for_change_of_mind():
    assert store.check_return_eligibility(1047, "change_of_mind")["eligible"] is False


def test_damaged_groceries_are_refunded_with_delivery_charge():
    # 2 x 650 BDT = 1300 < 2000, delivered in Dhaka -> 60 BDT delivery refunded too
    result = store.check_return_eligibility(1047, "damaged")
    assert result["eligible"] is True
    assert result["refund_amount_bdt"] == 1360


def test_change_of_mind_does_not_refund_delivery_charge():
    assert store.check_return_eligibility(1047, "change_of_mind")["eligible"] is False
    result = store.check_return_eligibility(1041, "change_of_mind")
    assert result["refund_amount_bdt"] == 1800


def test_orders_not_yet_delivered_cannot_be_returned():
    assert store.check_return_eligibility(1044, "damaged")["eligible"] is False  # shipped
    assert store.check_return_eligibility(1045, "damaged")["eligible"] is False  # processing
    assert store.check_return_eligibility(1046, "damaged")["eligible"] is False  # cancelled


def test_unknown_reason_is_rejected():
    assert store.check_return_eligibility(1042, "too_expensive")["eligible"] is False


def test_approved_refund_is_recorded_and_blocks_duplicates():
    first = store.record_refund_decision(1042, "damaged", approved=True, reviewed_by="tester")
    assert first["recorded"] is True and first["status"] == "approved"
    second = store.record_refund_decision(1042, "damaged", approved=True, reviewed_by="tester")
    assert second["recorded"] is False


def test_rejected_refund_does_not_block_a_later_request():
    store.record_refund_decision(1041, "change_of_mind", approved=False, reviewed_by="tester")
    assert store.check_return_eligibility(1041, "change_of_mind")["eligible"] is True


def test_audit_trail_lists_decisions_newest_first():
    store.record_refund_decision(1042, "damaged", approved=True, reviewed_by="a", review_note="ok")
    store.record_refund_decision(1041, "change_of_mind", approved=False, reviewed_by="b")
    trail = store.list_refund_requests()
    assert [r["order_id"] for r in trail] == [1041, 1042]
    assert trail[1]["review_note"] == "ok"