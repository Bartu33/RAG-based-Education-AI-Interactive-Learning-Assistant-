from datetime import datetime
import pandas as pd, streamlit as st
from core import styles
from core.ui_components import page_header
from core.board import fix_markdown
from core.steps import as_list
from core import api_client as api
from core.state import log_out, show_figure, token
page_header("My Results", "Practice history", "Every test you took, with your answers, the correct ones and the feedback.", "insights")

try:
    data = api.history(token())
except api.ApiError as exc:
    if exc.status == 401:
        log_out("Your session expired, please log in again.")
    st.error(f"Backend error: {exc}"); st.stop()
tests, total = data["tests"], data["summary"]
if not tests:
    st.info("No tests yet. Generate questions on the Question Generation page; every set you generate "
            "appears here as a test with your answers and the correct ones.")
    st.page_link("views/question_gen.py", label="Practice questions", icon=":material/arrow_forward:")
    st.stop()


def local(ts: str) -> str:
    return datetime.fromisoformat(ts).astimezone().strftime("%d %b %Y, %H:%M")


def results_line(s: dict) -> str:
    parts = [f"{s['answered']}/{s['questions']} answered"]
    if s["choice"]["count"]:
        parts.append(f"{s['choice']['correct']}/{s['choice']['count']} correct")
    if s["open"]["average"] is not None:
        parts.append(f"open avg {s['open']['average']:.0f}/100")
    return " · ".join(parts)


# --- overall ---
m = st.container(key="results_summary").columns(3)   # keyed only for styling (styles.css)
m[0].metric(":material/assignment: Tests", total["tests"], f"{total['answered']} of {total['questions']} questions answered", delta_color="off")
c = total["choice"]
m[1].metric(":material/task_alt: Choice accuracy", f"{100 * c['correct'] / c['count']:.0f}%" if c["count"] else "—",
            f"{c['correct']} of {c['count']} correct" if c["count"] else None, delta_color="off")
o = total["open"]
m[2].metric(":material/rate_review: Open questions (avg)", f"{o['average']:.0f}/100" if o["average"] is not None else "—",
            f"{o['count']} graded" if o["count"] else None, delta_color="off")
courses = sorted({t["course"] for t in tests})
course = st.selectbox("Course", ["All courses"] + courses) if len(courses) > 1 else "All courses"


# --- progress per lecture (week) and per topic (personalization): one card with tables per course ---
STATUS = {"weak": "🟠 Revise", "ok": "🟢 Good", "not_enough_data": "⚪ Need 3 answers"}


def progress_table(items: list[dict], first: str, label, asked: bool = True) -> None:
    order = {"weak": 0, "ok": 1, "not_enough_data": 2}
    items = sorted(items, key=lambda it: (order[it["status"]], it["mastery"] or 0, -it["answers"]))
    rows = [{first: label(it), "Mastery": it["mastery"], "Answers": f"{it['answers']}" +
             (f" / 3" if it["status"] == "not_enough_data" else ""),
             **({"Asked": it.get("questions_asked") or 0} if asked else {}), "Status": STATUS[it["status"]]}
            for it in items]
    st.dataframe(rows, hide_index=True, width="stretch",
                 column_config={first: st.column_config.TextColumn(width="medium"),
                                "Mastery": st.column_config.ProgressColumn(
                                    "Mastery", min_value=0, max_value=100, format="%d%%",
                                    help="Recent answers count more. Empty: fewer than 3 answers."),
                                "Answers": st.column_config.TextColumn(width="small"),
                                "Asked": st.column_config.NumberColumn(
                                    "Asked", width="small", help="Questions you asked about it in the last 14 days"),
                                "Status": st.column_config.TextColumn(width="small")})


try:
    prog = api.progress(token())["courses"]
except api.ApiError:
    prog = []
prog = [p for p in prog if (course == "All courses" or p["course"] == course) and (p["lectures"] or p["topics"])]
if prog:
    progress_box = st.expander("Progress by week and topic", icon=":material/trending_up:", expanded=True)
    progress_box.caption("Mastery = your recent answers on the week / topic (choice: right or wrong, open: rubric score). "
               "Below 70% it is marked **Revise** and suggested on the Overview. Only you can see this.")
    for p in prog:
        with progress_box, st.container(border=True, key=f"prog_{p['course']}"):
            st.markdown(f"#### {p['course']}")
            weeks, topics = st.container(), st.container()   # stacked: each table gets the full width
            with weeks:
                st.markdown("**By week**")
                if p["lectures"]:
                    progress_table(p["lectures"], "Week", lambda it: f"Lecture {it['lecture']}", asked=False)
                else:
                    st.caption("No answers yet.")
            with topics:
                st.markdown("**By topic**")
                if p["topics"]:
                    progress_table(p["topics"], "Topic",
                                   lambda it: it["topic"] + (f" · L{it['lecture']}" if it.get("lecture") else ""))
                elif not p["has_topics"]:
                    st.caption("Topics are not listed for this course yet (Settings → Topics), so answers are "
                               "grouped by week only.")
                else:
                    st.caption("No answers matched to a topic yet.")


def show_question(i: int, q: dict, course: str) -> None:
    a = q["attempt"]
    if a is None:
        mark = ":gray[:material/radio_button_unchecked:]"
    elif a["is_correct"] is not None:
        mark = ":green[:material/check_circle:]" if a["is_correct"] else ":red[:material/cancel:]"
    else:
        mark = (":green[:material/check_circle:]" if a["score"] >= 70 else
                ":orange[:material/remove_circle:]" if a["score"] >= 50 else ":red[:material/cancel:]")
    score = f" · {a['score']}/100" if a and a["score"] is not None else ""
    st.markdown(f"{mark} **{i}.** " + fix_markdown(q["question"]))
    st.caption(f"{q['type']}{score}" + (f" · answered {a['tries']} times, latest shown" if a and a["tries"] > 1 else ""))
    if q.get("figure"):
        show_figure(course, q["figure"])
    if q.get("options"):
        st.write("  \n".join(f"{k}) {o}" for k, o in zip("ABCD", q["options"])))
    left, right = st.columns(2)
    with left:
        st.markdown("**Your answer**")
        if a is None:
            st.info("Not answered")
        else:
            ok = a["is_correct"] if a["is_correct"] is not None else a["score"] >= 70
            weak = a["is_correct"] is None and 50 <= a["score"] < 70
            (st.success if ok else st.warning if weak else st.error)(a["student_answer"])
    with right:
        st.markdown("**Correct answer**")
        st.success(fix_markdown(q["correct_answer"]))
    if q.get("explanation"):
        st.markdown(fix_markdown(as_list(q["explanation"])))
    if a and a["feedback"]:
        st.markdown("**Feedback you received**")
        st.write("  \n".join(f"• {f}" for f in a["feedback"]))
    if q.get("source"):
        st.caption(f":material/attach_file: {q['source']}")


# --- tests, newest first ---
for t in tests:
    if course != "All courses" and t["course"] != course:
        continue
    where = t["course"] + (f" · Lecture {t['lecture']}" if t["lecture"] else "")
    label = f"Test {t['number']} · {where} · {local(t['created'])} — {results_line(t['summary'])}"
    with st.expander(label, icon=":material/assignment:"):
        st.caption(f"{len(t['questions'])} questions · {t['difficulty'] or ''}")
        for i, q in enumerate(t["questions"], 1):
            if i > 1:
                st.divider()
            show_question(i, q, t["course"])

# --- export / clear ---
st.divider()
rows = [{"test": t["number"], "created": local(t["created"]), "course": t["course"], "lecture": t["lecture"],
         "question": q["question"], "type": q["type"],
         "your answer": q["attempt"]["student_answer"] if q["attempt"] else "",
         "correct answer": q["correct_answer"],
         "correct": q["attempt"]["is_correct"] if q["attempt"] else None,
         "score": q["attempt"]["score"] if q["attempt"] else None}
        for t in tests for q in t["questions"]]
c1, c2 = st.columns(2)
c1.download_button("Download as CSV", pd.DataFrame(rows).to_csv(index=False), "my_results.csv", icon=":material/download:")
with c2.popover("Clear my history", icon=":material/delete:"):
    st.write(f"This deletes all {len(tests)} tests and your answers.")
    if st.button("Delete", type="primary"):
        try:
            api.clear_history(token()); st.rerun()
        except api.ApiError as exc:
            st.error(str(exc))
