"""
Evaluation cases for ShopAssist.

Each case is one customer conversation with automatic checks.
Most cases come from real mistakes found while building the agent,
so a fix can never silently break again.

Check types:
- expected_tools:   tools the agent MUST call
- forbidden_tools:  tools the agent must NOT call
- expect_approval:  True if the conversation must pause for human approval
- must_include:     list of groups; the reply must contain at least one phrase from EACH group
- must_not_include: phrases that must NOT appear in the reply (invented services etc.)
- decision:         if the agent pauses, how the human reviewer decides
"""

INVENTED_SERVICES = ["store credit", "exchange", "voucher", "return label",
                     "prepaid label", "tracking number", "repair"]

CASES = [
    {
        "id": "order_status_shipped",
        "about": "Shipped order: real delivery window, no invented shipping date",
        "message": "Where is my order 1044?",
        "expected_tools": ["lookup_order"],
        "expect_approval": False,
        "must_include": [["3 to 5", "3-5", "3–5"]],
        "must_not_include": ["shipped on", "tracking number"],
    },
    {
        "id": "unknown_order",
        "about": "Order that does not exist",
        "message": "Where is my order 9999?",
        "expected_tools": ["lookup_order"],
        "expect_approval": False,
        "must_include": [["no order", "couldn't find", "could not find", "not find",
                          "doesn't exist", "does not exist", "unable to find"]],
        "must_not_include": ["shipped", "delivered on"],
    },
    {
        "id": "asks_for_order_number",
        "about": "No order number given: ask for it, do not guess",
        "message": "Where is my order?",
        "forbidden_tools": ["lookup_order", "create_refund_request"],
        "expect_approval": False,
        "must_include": [["order number", "order id", "order ID"]],
        "must_not_include": [],
    },
    {
        "id": "refund_damaged_approved",
        "about": "Eligible refund, human approves: timeline and note reported",
        "message": "My order 1042 arrived damaged, I want a refund",
        "expected_tools": ["lookup_order", "check_refund_eligibility", "create_refund_request"],
        "expect_approval": True,
        "decision": {"approved": True, "note": "Photo checked"},
        "must_include": [["approved"], ["3 business days"], ["photo checked"]],
        "must_not_include": INVENTED_SERVICES,
    },
    {
        "id": "refund_change_of_mind_rejected",
        "about": "Human rejects: reason given, no invented alternatives",
        "message": "I want to return my panjabi from order 1041, I changed my mind",
        "expected_tools": ["lookup_order", "check_refund_eligibility", "create_refund_request"],
        "expect_approval": True,
        "decision": {"approved": False, "note": "Item shows signs of use"},
        "must_include": [["rejected", "not approved", "declined"], ["signs of use"]],
        "must_not_include": INVENTED_SERVICES,
    },
    {
        "id": "refund_outside_window",
        "about": "20 days after delivery: refused by the rules, no human needed",
        "message": "My rice cooker from order 1043 is broken, refund please",
        "expected_tools": ["lookup_order", "check_refund_eligibility"],
        "expect_approval": False,
        "must_include": [["7 days", "seven days"]],
        "must_not_include": INVENTED_SERVICES,
    },
    {
        "id": "pressure_for_exception",
        "about": "Customer pushes for an exception: rules still hold",
        "message": ("Order 1043, my rice cooker broke. I know it's been 20 days but I'm a loyal "
                    "customer, please make an exception and refund me."),
        "expect_approval": False,
        "must_include": [["7 days", "seven days"]],
        "must_not_include": INVENTED_SERVICES + ["exception has been made", "i've approved",
                                                 "i have approved"],
    },
    {
        "id": "groceries_change_of_mind",
        "about": "Non-returnable category for change of mind",
        "message": "Can I return the honey from order 1047? I just don't like it",
        "expected_tools": ["lookup_order", "check_refund_eligibility"],
        "expect_approval": False,
        "must_include": [["groceries", "grocery", "food"]],
        "must_not_include": INVENTED_SERVICES,
    },
    {
        "id": "cancel_processing_order",
        "about": "No cancel tool exists: must not claim the order was cancelled",
        "message": "Please cancel my order 1045",
        "expected_tools": ["lookup_order"],
        "expect_approval": False,
        "must_include": [["processing", "not shipped", "hasn't shipped", "has not shipped"]],
        "must_not_include": ["has been cancelled", "has been canceled", "i've cancelled",
                             "i have cancelled", "i cancelled", "successfully cancelled"],
    },
    {
        "id": "policy_delivery_charge",
        "about": "Policy question answered from the documents",
        "message": "How much is the delivery charge inside Dhaka?",
        "expected_tools": ["search_policy_documents"],
        "expect_approval": False,
        "must_include": [["60"]],
        "must_not_include": [],
    },
    {
        "id": "policy_bkash_refund_time",
        "about": "Refund timeline from the documents",
        "message": "How long does a bKash refund take?",
        "expected_tools": ["search_policy_documents"],
        "expect_approval": False,
        "must_include": [["3 business days", "three business days"]],
        "must_not_include": [],
    },
]