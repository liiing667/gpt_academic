"""Offline placeholder for ``pymdownx.superfences``."""


def fence_code_format(source, language, css_class, options, md, **kwargs):
    """Return a plain fenced block; only the symbol is imported in tests."""

    return f'<pre class="{css_class}"><code>{source}</code></pre>'
