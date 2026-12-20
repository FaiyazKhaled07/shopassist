"""
ShopAssist web UI (Streamlit).

Two views:
- Chat: a customer talks to the assistant
- Support desk: a support agent approves or rejects refund requests

The UI only talks to the FastAPI backend (it never touches the agent directly).

Run (with the API already running on port 8000):
    streamlit run ui/streamlit_app.py
"""

import html
import os

import httpx
import markdown
import streamlit as st

API_URL = os.getenv("API_URL", "http://127.0.0.1:8000")

REASON_LABELS = {
    "damaged": "Damaged on arrival",
    "wrong_item": "Wrong item sent",
    "change_of_mind": "Change of mind",
}

st.set_page_config(page_title="ShopNest support", layout="centered")

# ---------------------------------------------------------------------------
# Look and feel: courier-slip paper, carbon-copy ink, one rubber stamp
# ---------------------------------------------------------------------------
st.markdown(
    """
<style>
@import url('https://fonts.googleapis.com/css2?family=Archivo:wdth,wght@62..125,400..800&display=swap');

:root {
  --paper: #EDF1F2;
  --slip: #FBFCFC;
  --ink: #23305E;
  --rule: #B9C3CC;
  --stamp: #B3261E;
  --ledger: #2E6B4F;
}

html, body, [class*="st-"], .stMarkdown, button, input, textarea {
  font-family: 'Archivo', sans-serif !important;
  font-stretch: 100%;
}

.block-container { padding-top: 2.5rem; max-width: 760px; }

.masthead { border-bottom: 2px solid var(--ink); padding-bottom: .6rem; margin-bottom: 1.4rem; }
.masthead .wordmark {
  font-stretch: 62%; font-weight: 800; font-size: 3.1rem; line-height: 1;
  color: var(--ink); margin: 0; padding: 0; letter-spacing: -.01em;
}
.masthead p { margin: .35rem 0 0; color: #4A5470; font-size: 1rem; }

/* Ticket transcript: label column + text, thin rules between entries */
.entry {
  display: grid; grid-template-columns: 6.5rem 1fr; gap: 1rem;
  padding: .9rem 0; border-bottom: 1px solid var(--rule);
}
.entry .who {
  font-stretch: 75%; font-weight: 700; font-size: .95rem; color: var(--ink);
  padding-top: .1rem;
}
.entry.customer .who { color: #5A6480; }
.entry .text { color: #1E2433; line-height: 1.55; font-size: 1rem; }
.entry .text p { margin: 0 0 .5rem; }
.entry .text p:last-child { margin-bottom: 0; }
.entry .text ul { margin: .2rem 0 .4rem 1.1rem; padding: 0; }

.empty { color: #5A6480; padding: 1.2rem 0; border-bottom: 1px solid var(--rule); }

/* Courier slip */
.slip {
  position: relative; background: var(--slip); border: 1px solid var(--rule);
  border-top: 2px dashed var(--rule); padding: 1.1rem 1.25rem 1rem; margin: .4rem 0 .8rem;
}
.slip .slip-title {
  font-stretch: 70%; font-weight: 800; font-size: 1.45rem; color: var(--ink);
  margin: 0 0 .7rem; padding: 0;
}
.slip dl { display: grid; grid-template-columns: 8rem 1fr; gap: .3rem 1rem; margin: 0; }
.slip dt { color: #5A6480; font-size: .92rem; }
.slip dd { margin: 0; color: #1E2433; font-variant-numeric: tabular-nums; }
.slip .amount { font-weight: 700; font-size: 1.15rem; color: var(--ink); }

.waiting { border-top-style: dashed; color: #3B4566; }

/* The rubber stamp: the one loud element */
.stamp {
  position: absolute; right: 1.4rem; top: 1.2rem; transform: rotate(-9deg);
  font-stretch: 62%; font-weight: 800; font-size: 1.9rem; letter-spacing: .06em;
  padding: .15rem .7rem; border: 3px solid currentColor; outline: 1px solid currentColor;
  outline-offset: 3px; opacity: .85;
}
.stamp.approved { color: var(--ledger); }
.stamp.rejected { color: var(--stamp); }

/* Decision history: a plain ruled register */
.section-title {
  font-stretch: 70%; font-weight: 800; font-size: 1.45rem; color: var(--ink);
  margin: 2rem 0 .5rem;
}
table.register, table.register th, table.register td {
  border-left: none !important; border-right: none !important;
  border-top: none !important; background: transparent !important;
}
table.register td.approved { color: var(--ledger) !important; }
table.register td.rejected { color: var(--stamp) !important; }
table.register { width: 100%; border-collapse: collapse; font-variant-numeric: tabular-nums; }
table.register th {
  text-align: left; font-stretch: 75%; font-weight: 700; color: var(--ink);
  border-bottom: 2px solid var(--ink); padding: .4rem .5rem .4rem 0; font-size: .95rem;
}
table.register td { border-bottom: 1px solid var(--rule); padding: .5rem .5rem .5rem 0; color: #1E2433; }
td.approved { color: var(--ledger); font-weight: 700; }
td.rejected { color: var(--stamp); font-weight: 700; }

/* Buttons: flat, square, ink */
.stButton > button {
  border-radius: 0; border: 1.5px solid var(--ink); background: var(--slip); color: var(--ink);
  font-weight: 700;
}
.stButton > button:hover { background: var(--ink); color: var(--slip); border-color: var(--ink); }
.stButton > button:focus-visible { outline: 3px solid #7C8FD6; outline-offset: 2px; }
.stTextInput input, [data-testid="stChatInput"], [data-testid="stChatInput"] > div,
[data-testid="stChatInput"] textarea, [data-testid="stChatInput"] button { border-radius: 0 !important; }

@media (max-width: 640px) {
  .entry { grid-template-columns: 1fr; gap: .25rem; }
  .slip dl { grid-template-columns: 1fr; }
  .stamp { position: static; display: inline-block; margin-bottom: .6rem; }
}
</style>
""",
    unsafe_allow_html=True,
)


# ---------------------------------------------------------------------------
# API helpers
# ---------------------------------------------------------------------------
def api(method: str, path: str, **kwargs):
    """Call the FastAPI backend. Returns (data, error_message)."""
    try:
        response = httpx.request(method, f"{API_URL}{path}", timeout=60, **kwargs)
    except httpx.HTTPError:
        return None, (f"The support service at {API_URL} is not reachable. "
                      "Start it with: uvicorn app.api:app --port 8000")
    if response.status_code >= 400:
        detail = response.json().get("detail", response.text) if response.content else response.text
        return None, str(detail)
    return response.json(), None



def render_markdown(text: str) -> str:
    """Turn the assistant's markdown into safe HTML (any HTML in the text is escaped)."""
    # LLMs often start a list right after a sentence, without the blank line
    # that markdown requires. Insert it so lists render as real lists.
    lines, fixed = text.splitlines(), []
    for i, line in enumerate(lines):
        is_item = line.lstrip().startswith(("- ", "* "))
        prev = lines[i - 1] if i else ""
        prev_is_item = prev.lstrip().startswith(("- ", "* "))
        if is_item and prev.strip() and not prev_is_item:
            fixed.append("")
        fixed.append(line)
    return markdown.markdown(html.escape("\n".join(fixed)), extensions=["sane_lists"])


def bdt(amount) -> str:
    return f"BDT {amount:,}"


def slip_html(req: dict, stamp: str | None = None) -> str:
    stamp_html = f'<div class="stamp {stamp}">{stamp.upper()}</div>' if stamp else ""
    return f"""
<div class="slip">
  {stamp_html}
  <div class="slip-title">Refund for order {req['order_id']}</div>
  <dl>
    <dt>Customer</dt><dd>{html.escape(str(req['customer']))}</dd>
    <dt>Product</dt><dd>{html.escape(str(req['product']))}</dd>
    <dt>Reason</dt><dd>{REASON_LABELS.get(req['reason'], req['reason'])}</dd>
    <dt>Paid with</dt><dd>{html.escape(str(req['payment_method']))}</dd>
    <dt>Refund</dt><dd class="amount">{bdt(req['amount_bdt'])}</dd>
  </dl>
</div>"""


# ---------------------------------------------------------------------------
# Page
# ---------------------------------------------------------------------------
st.markdown(
    '<div class="masthead"><div class="wordmark" role="heading" aria-level="1">ShopNest</div>'
    "<p>Help with orders, returns and delivery.</p></div>",
    unsafe_allow_html=True,
)

chat_tab, desk_tab = st.tabs(["Chat", "Support desk"])

# ----------------------------- Customer chat -------------------------------
with chat_tab:
    st.session_state.setdefault("thread_id", None)
    st.session_state.setdefault("chat_error", None)

    history, status = [], "completed"
    if st.session_state.thread_id:
        data, error = api("GET", f"/threads/{st.session_state.thread_id}")
        if data:
            history, status = data["messages"], data["status"]

    if not history:
        st.markdown(
            '<div class="empty">Ask about an order, a return or delivery. '
            "Order numbers look like 1042.</div>",
            unsafe_allow_html=True,
        )
    for msg in history:
        who = "You" if msg["role"] == "customer" else "ShopNest"
        st.markdown(
            f'<div class="entry {msg["role"]}"><div class="who">{who}</div>'
            f'<div class="text">{render_markdown(msg["content"])}</div></div>',
            unsafe_allow_html=True,
        )

    if status == "pending_approval":
        st.markdown(
            '<div class="slip waiting">A support agent is reviewing your refund request. '
            "The conversation continues once they decide.</div>",
            unsafe_allow_html=True,
        )
        if st.button("Check for a decision"):
            st.rerun()

    if st.session_state.chat_error:
        st.error(st.session_state.chat_error)

    cols = st.columns([1, 3])
    if st.session_state.thread_id and cols[0].button("New conversation"):
        st.session_state.thread_id = None
        st.session_state.chat_error = None
        st.rerun()

    prompt = st.chat_input(
        "Write your message",
        disabled=(status == "pending_approval"),
    )
    if prompt:
        with st.spinner("ShopNest is checking..."):
            data, error = api(
                "POST", "/chat",
                json={"message": prompt, "thread_id": st.session_state.thread_id},
            )
        st.session_state.chat_error = error
        if data:
            st.session_state.thread_id = data["thread_id"]
        st.rerun()

# ------------------------------ Support desk -------------------------------
with desk_tab:
    st.session_state.setdefault("last_decision", None)

    last = st.session_state.last_decision
    if last:
        st.markdown(slip_html(last["request"], stamp=last["stamp"]), unsafe_allow_html=True)

    pending, error = api("GET", "/approvals")
    if error:
        st.error(error)
    elif not pending:
        st.markdown(
            '<div class="empty">No refunds are waiting. New requests appear here '
            "when the assistant needs a decision.</div>",
            unsafe_allow_html=True,
        )
    else:
        for req in pending:
            tid = req["thread_id"]
            st.markdown(slip_html(req), unsafe_allow_html=True)
            note = st.text_input("Note to the customer", key=f"note-{tid}",
                                 placeholder="Optional, for example: photo checked")
            approve_col, reject_col, _ = st.columns([1, 1, 2])
            choice = None
            if approve_col.button("Approve refund", key=f"approve-{tid}"):
                choice = True
            if reject_col.button("Reject refund", key=f"reject-{tid}"):
                choice = False
            if choice is not None:
                with st.spinner("Sending the decision..."):
                    _, err = api("POST", f"/approvals/{tid}",
                                 json={"approved": choice, "note": note})
                if err:
                    st.error(err)
                else:
                    st.session_state.last_decision = {
                        "request": req, "stamp": "approved" if choice else "rejected",
                    }
                    st.rerun()

    refunds, _ = api("GET", "/refunds")
    if refunds:
        st.markdown('<div class="section-title">Decision history</div>', unsafe_allow_html=True)
        rows = "".join(
            f"<tr><td>{r['order_id']}</td><td>{html.escape(r['product_name'])}</td>"
            f"<td>{bdt(r['amount_bdt'])}</td>"
            f"<td class=\"{r['status']}\">{r['status'].capitalize()}</td>"
            f"<td>{html.escape(r['review_note'] or '')}</td></tr>"
            for r in refunds
        )
        st.markdown(
            '<table class="register"><thead><tr><th>Order</th><th>Product</th>'
            "<th>Amount</th><th>Decision</th><th>Note</th></tr></thead>"
            f"<tbody>{rows}</tbody></table>",
            unsafe_allow_html=True,
        )