Getting started
===============

Follow these steps from a clean checkout of the repository to install dependencies, retrieve raw data, run the full DVC pipeline (including Great Expectations validation, cleaning, featurization, training, and evaluation), and execute the test suite.

1. **Install dependencies and create the virtual environment:**

      ```bash
      uv sync --all-group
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

Additionally to build the docker image run (also with no-toxic-api:tag, where tag is the version number):

 ```bash
 docker build -t no-toxic-api .
 ```

 The image can then be run with (also here you can use a specific tag):

 ```bash
 docker run -d -p 55000:55000 --env-file .env --name no-toxic-service no-toxic-api
 ```

In order to make it work a local .env file is needed with a key DAGSHUB_USER_TOKEN
