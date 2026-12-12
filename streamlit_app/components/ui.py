"""Reusable UI building blocks shared by every page."""
import html
from pathlib import Path
import streamlit as st

ROOT = Path(__file__).resolve().parent.parent

DEMO_NOTE = ("Sample data. No scheduling engine is connected to this interface yet, so this page shows a fixed "
             "example schedule rather than the result of an algorithm run.")


def load_css() -> None:
    css = (ROOT / "styles" / "style.css").read_text(encoding="utf-8")
    st.markdown(f"<style>{css}</style>", unsafe_allow_html=True)


def md(markup: str) -> None:
    """Render raw HTML. Callers must pass single-block HTML without blank lines."""
    st.markdown(markup.strip(), unsafe_allow_html=True)


def esc(s) -> str:
    return html.escape(str(s))


def tag(text: str, tone: str = "neutral") -> str:
    """Small inline status label. tone: neutral | ok | warn | err."""
    cls = "tag" if tone == "neutral" else f"tag tag-{tone}"
    return f'<span class="{cls}">{esc(text)}</span>'


def page_header(title: str, description: str = "", step: str | None = None) -> None:
    step_html = f'<div class="step-label">{esc(step)}</div>' if step else ""
    desc_html = f"<p>{esc(description)}</p>" if description else ""
    md(f'<div class="page-header">{step_html}<h1>{esc(title)}</h1>{desc_html}</div>')


def section_label(text: str) -> None:
    md(f'<div class="section-label">{esc(text)}</div>')


def key_values(pairs) -> None:
    md("".join(f'<div class="kv"><span>{esc(k)}</span><b>{esc(v)}</b></div>' for k, v in pairs))


def demo_notice(text: str = DEMO_NOTE) -> None:
    st.info(text, icon=":material/science:")


# "ghost" keeps the historical key prefix for Back buttons but is rendered as a regular secondary button.
_TYPES = {"primary": "primary", "secondary": "secondary", "ghost": "secondary", "link": "tertiary"}


def btn(label: str, key: str, variant: str = "primary", icon_name: str | None = None, *,
        on_click=None, args=(), kwargs=None, disabled: bool = False, full: bool = False) -> bool:
    """st.button wrapper. The widget key keeps the `<variant>_<key>` convention used by earlier versions."""
    icons = {"arrow": ":material/arrow_forward:", "back": ":material/arrow_back:", "plus": ":material/add:",
             "upload": ":material/upload:", "refresh": ":material/refresh:", "download": ":material/download:"}
    return st.button(label, key=f"{variant}_{key}", type=_TYPES[variant], icon=icons.get(icon_name) if icon_name else None,
                     on_click=on_click, args=args, kwargs=kwargs, disabled=disabled, width="stretch" if full else "content")


def nav_bar(*, back: tuple | None = None, forward: tuple | None = None, forward_disabled: bool = False,
            forward_variant: str = "primary") -> None:
    """Consistent Back / Continue row.

    back / forward = (label, key, page[, extra_state_dict]).
    """
    from state import go  # local import: state imports data, keep ui importable on its own
    st.divider()
    left, _, right = st.columns([1.3, 2.4, 1.6])
    if back:
        label, key, page, *extra = back
        with left:
            btn(label, key, "ghost", "back", on_click=go, args=(page,), kwargs=extra[0] if extra else None, full=True)
    if forward:
        label, key, page, *extra = forward
        with right:
            btn(label, key, forward_variant, "arrow", on_click=go, args=(page,), kwargs=extra[0] if extra else None,
                disabled=forward_disabled, full=True)
