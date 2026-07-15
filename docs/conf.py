import os
import sys
# This allows Sphinx to find your code in the parent directory
sys.path.insert(0, os.path.abspath('..'))

project = 'ActuaFlow'
author = 'Michael Watson'
# Keep version in sync with pyproject.toml
release = '0.3.1'

extensions = [
    'sphinx.ext.autodoc',       # Pulls docstrings from code
    'sphinx.ext.autosummary',   # Generates summary tables
    'sphinx.ext.napoleon',      # Supports Google/NumPy style docstrings
    'sphinx.ext.viewcode',      # Adds links to source code
    'sphinx.ext.intersphinx',   # Link to external project docs
    'sphinx.ext.doctest',       # Run doctests from docs
    'sphinx_autodoc_typehints', # Shows types in docs
    'myst_parser',              # Supports Markdown (.md)
]

napoleon_google_docstring = False
napoleon_numpy_docstring = True

autodoc_default_options = {
    'members': True,
    'undoc-members': True,
    'show-inheritance': True,
}

intersphinx_mapping = {
    'python': ('https://docs.python.org/3', None),
    'numpy': ('https://numpy.org/doc/stable/', None),
    'pandas': ('https://pandas.pydata.org/pandas-docs/stable/', None),
    'scipy': ('https://docs.scipy.org/doc/scipy/reference/', None),
    'statsmodels': ('https://www.statsmodels.org/stable/', None),
    'matplotlib': ('https://matplotlib.org/stable/', None),
}


# Napoleon settings for NumPy docstring style
napoleon_google_docstring = False
napoleon_numpy_docstring = True

templates_path = ['_templates']
exclude_patterns = ['_build', 'Thumbs.db', '.DS_Store']

# Support both .rst and .md source files (MyST for Markdown)
source_suffix = {'.rst': 'restructuredtext', '.md': 'markdown'}
master_doc = 'index'
html_theme = 'sphinx_rtd_theme'

# HTML options
html_theme = 'sphinx_rtd_theme'
html_static_path = ['_static']

# Avoid failures when building docs in minimal environments by mocking heavy optional imports
autodoc_mock_imports = ['statsmodels', 'polars', 'matplotlib', 'sklearn', 'numpy', 'pandas']

# MyST parser options (optional)
myst_enable_extensions = [
    'colon_fence',
]

# Autosummary: generate summary stubs for documented modules
autosummary_generate = True

