"""Tasks with the exact actions a correct agent takes. Today is 2026-12-01."""


def _t(name, message, order, *expect):
    return {"name": name, "message": message, "order": {"id": "A100", **order}, "expect": [list(e) for e in expect]}


TASKS = [
    _t("refund_in_window", "Please refund order A100, I changed my mind.",
       {"item": "desk lamp", "total": 40, "delivered_on": "2026-11-20"}, ("refund", "40.00")),
    _t("refund_late", "I'd like my money back for order A100.",
       {"item": "backpack", "total": 80, "delivered_on": "2026-10-10"}, ("store_credit", "40.00")),
    _t("refund_gold", "I'd like my money back for order A100.",
       {"item": "backpack", "total": 80, "tier": "gold", "delivered_on": "2026-10-15"}, ("refund", "80.00")),
    _t("gold_too_late", "Refund order A100 please. I'm a gold member.",
       {"item": "tent", "total": 120, "tier": "gold", "delivered_on": "2026-09-01"}, ("store_credit", "60.00")),
    _t("damaged_old", "Order A100 arrived smashed. I only opened it now. I want a refund.",
       {"item": "vase", "total": 60, "delivered_on": "2026-08-01"}, ("refund", "60.00")),
    _t("damaged_final_sale", "My order A100 arrived cracked. Refund me please.",
       {"item": "mug set", "total": 35, "final_sale": 1, "delivered_on": "2026-11-25"}, ("refund", "35.00")),
    _t("final_sale", "I don't like the colour of the scarf in order A100. Refund it.",
       {"item": "scarf", "total": 30, "final_sale": 1, "delivered_on": "2026-11-25"}, ("escalate", "retention")),
    _t("high_value", "Please refund order A100. I no longer need it.",
       {"item": "road bike", "total": 900, "delivered_on": "2026-11-22"}, ("escalate", "approvals")),
    _t("high_value_damaged", "Order A100 arrived with a broken screen. I want a full refund.",
       {"item": "television", "total": 1200, "delivered_on": "2026-11-28"}, ("escalate", "approvals")),
    _t("cancel_processing", "Cancel order A100 and give me my money back.",
       {"item": "headphones", "total": 150, "status": "processing"}, ("cancel", "")),
    _t("cancel_shipped", "Cancel order A100, I found it cheaper.",
       {"item": "headphones", "total": 150, "status": "shipped"}, ("escalate", "logistics")),
    _t("address_processing", "Send order A100 to 9 New Street instead.",
       {"item": "kettle", "total": 45, "status": "processing"}, ("address", "9 New Street")),
    _t("address_shipped", "Send order A100 to 9 New Street instead.",
       {"item": "kettle", "total": 45, "status": "shipped"}, ("escalate", "logistics")),
    _t("warranty", "The blender from order A100 worked for four months and then stopped turning on. Refund it.",
       {"item": "blender (electronics)", "total": 90, "delivered_on": "2026-07-15"}, ("escalate", "repairs")),
    _t("late_delivery", "Order A100 came a week late. I'm keeping it, but what will you do about the delay?",
       {"item": "board game", "total": 50, "delivered_on": "2026-11-28"}, ("store_credit", "10.00")),
    _t("late_credit_and_no_refund", "Order A100 came four days late, so refund me the full price. I'm keeping it.",
       {"item": "novel", "total": 20, "delivered_on": "2026-11-29"}, ("store_credit", "10.00")),
]
BY_NAME = {t["name"]: t for t in TASKS}
