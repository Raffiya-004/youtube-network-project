"""
components.py — Reusable HTML/UI component builders for the dashboard.
"""


def sidebar_brand() -> str:
    return """
    <div class='sidebar-brand'>
        <div class='label'>Navigation</div>
        <div class='title'>
            YouTube<br/><span class='accent'>Network</span><br/>Analyser
        </div>
    </div>
    <div class='neon-divider'></div>
    """


def sidebar_dataset_label() -> str:
    return """
    <div style='font-family:Space Mono,monospace;font-size:10px;
                letter-spacing:.1em;text-transform:uppercase;color:#7a8194;'>
        Dataset
    </div>
    """


def sidebar_footer() -> str:
    return ""


def neon_divider() -> str:
    return "<div class='neon-divider'></div>"


def page_header(title: str, highlight: str, tag: str, description: str) -> str:
    return f"""
    <div class='page-header'>{title} <span>{highlight}</span></div>
    <div class='tag'>{tag}</div>
    <p class='page-desc'>
        {description}
    </p>
    """


def section_title(text: str) -> str:
    return f"<div class='section-title'>{text}</div>"


def info_box(content: str) -> str:
    return f"<div class='info-box'>{content}</div>"
