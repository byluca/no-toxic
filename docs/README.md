Generating the docs
----------

Use [MkDocs](https://www.mkdocs.org/) to update the documentation.

The configuration is in `docs/mkdocs.yml` and the source pages are in
`docs/docs/`. Run the following commands from the project root.

Build locally with:

    uv run mkdocs build --strict -f docs/mkdocs.yml

Serve locally with:

    uv run mkdocs serve -f docs/mkdocs.yml

Open <http://127.0.0.1:8000/> to preview the site.
