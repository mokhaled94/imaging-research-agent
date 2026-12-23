import uuid

import streamlit as st

from imaging_agent.config import Settings
from imaging_agent.graph import Step, create_default_agent, run

EXAMPLES = [
    "What do recent papers report about deep learning for coronary centerline extraction?",
    "Which DICOM attributes hold window width and centre, and what are their VRs?",
    "What is the volume in mL of 1,800 voxels at 0.7 x 0.7 x 1.25 mm?",
]

st.set_page_config(page_title="Imaging research agent", layout="wide")
st.title("Imaging research agent")


@st.cache_resource
def agent():
    return create_default_agent()


def show(step: Step) -> None:
    if step.kind == "plan":
        st.markdown(step.text)
    elif step.kind == "call":
        st.code(f"{step.tool}({step.text})", language="python")
    elif step.failed:
        st.warning(step.text)
    else:
        with st.expander(f"Result from {step.tool}"):
            st.text(step.text)


state = st.session_state
state.setdefault("thread", str(uuid.uuid4()))
state.setdefault("turns", [])

with st.sidebar:
    st.header("Session")
    st.write(f"Model: {Settings().llm}")
    st.write(f"Web search: {'on' if Settings().tavily_api_key else 'off (no Tavily key)'}")
    if st.button("New conversation"):
        state.thread, state.turns = str(uuid.uuid4()), []
        st.rerun()

for turn in state.turns:
    st.chat_message("user").write(turn["task"])
    with st.chat_message("assistant"):
        with st.status(f"{len(turn['steps'])} steps", state="complete"):
            for s in turn["steps"]:
                show(s)
        st.markdown(turn["answer"])

task = st.chat_input("Give the agent a research task")
if not state.turns and not task:
    st.write("Try one of these:")
    for example in EXAMPLES:
        if st.button(example):
            task = example

if task:
    st.chat_message("user").write(task)
    with st.chat_message("assistant"):
        steps, answer = [], ""
        try:
            with st.status("Working", expanded=True) as status:
                for s in run(agent(), task, state.thread):
                    if s.kind == "answer":
                        answer = s.text
                    else:
                        steps.append(s)
                        show(s)
                status.update(label=f"{len(steps)} steps", state="complete", expanded=False)
        except Exception as exc:
            st.error(f"The run stopped: {type(exc).__name__}. Check the API key and model name.")
            state.thread = str(uuid.uuid4())  # the old thread may hold an unanswered tool call
        else:
            st.markdown(answer)
            state.turns.append({"task": task, "steps": steps, "answer": answer})
