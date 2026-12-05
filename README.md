# IoT Agent · Embedded & IoT RAG assistant

The React UI connects to the local Python API. The API uses the Ollama URL from your Kaggle/ngrok session for **Llama 3.2 3B** and `nomic-embed-text`; it keeps using the local `qdrant_db/embedded_iot_kb` collection for retrieval. The model itself is not moved off Kaggle.

## Model

This project uses **Llama 3.2 3B**, served through Ollama inside a **Kaggle notebook** and exposed publicly with ngrok. The local API (`api.py`) sends prompts to that endpoint; the model is not hosted locally or bundled with the app. Start your Kaggle notebook, run the Ollama server there, and paste the resulting ngrok URL into the app's connection settings.

## Run locally

1. Install the Python dependencies in your environment:

   ```bash
   pip install -r requirements.txt
   ```

2. Start the API from the project root:

   ```bash
   uvicorn api:app --reload --port 8000
   ```

3. In another terminal, start the React app:

   ```bash
   cd frontend
   npm install
   npm run dev
   ```

4. Open the Vite URL (normally `http://localhost:5173`), choose **Connect model**, and paste the public ngrok URL printed by your running Kaggle notebook. Select **Test connection**. The endpoint should expose the Ollama API used by the existing app.

For a single-process deployment, build the UI with `cd frontend && npm run build`, then run `uvicorn api:app --host 0.0.0.0 --port 8000`. FastAPI serves `frontend/dist` when it exists. Set `CORS_ORIGINS` to a comma-separated list of trusted frontend origins if the UI is hosted separately.

The OpenRouter key is optional and is sent only with an individual request when answer verification is enabled. It is not saved in browser storage or by the API. Conversation history is stored in the browser's local storage and is not sent to the backend as chat memory.
