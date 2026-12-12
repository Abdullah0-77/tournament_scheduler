import streamlit as st
from components.ui import page_header, btn, section_label
from data import WORKFLOW
from state import go


def render() -> None:
    page_header("Tournament Scheduler")
    left, right = st.columns(2, gap="medium")
    with left:
        with st.container(border=True, key="entry_create"):
            st.subheader("Create a tournament")
            st.write("Enter teams, venues, dates and scheduling preferences step by step.")
            btn("Create tournament", "hero_create", "primary", "arrow", on_click=go, args=("create",))
    with right:
        with st.container(border=True, key="entry_import"):
            st.subheader("Upload a dataset")
            st.write("Import a CSV or ZIP file and validate it before continuing.")
            btn("Upload dataset", "hero_upload", "secondary", "upload", on_click=go, args=("upload",))


