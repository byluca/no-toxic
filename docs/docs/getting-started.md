Getting started
===============

Follow these steps from a clean checkout of the repository to install dependencies, retrieve raw data, run the full DVC pipeline (including Great Expectations validation, cleaning, featurization, training, and evaluation), and execute the test suite.

1. **Install dependencies and create the virtual environment:**

   ```bash
   uv sync
   ```

2. **Pull raw data and tracked artifacts from DVC remote storage:**

   ```bash
   uv run dvc pull
   ```

3. **Run the pipeline with DVC:**

   ```bash
   uv run dvc repro
   ```

And then if you want to run the whole test suite:

   ```bash
   uv run pytest -v
   ```
To start the REST API (`/docs`) and Gradio moderator interface (`/gradio`):

   ```bash
   uv run fastapi dev app/api.py
   ```

To run the MCP server: 

 ```bash
 uv run python app/mcp_server.py
 ```




