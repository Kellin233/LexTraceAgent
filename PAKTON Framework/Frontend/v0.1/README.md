# Frontend v0.1 (legacy Streamlit client)

This directory contains the legacy/local Streamlit client. It is retained for historical and compatibility use and is **not** the current v0.2 deployment target.

## Run locally

```bash
pip install streamlit
streamlit run chat.py
```

The client connects to a PAKTON API at `http://localhost:5001`. The example Streamlit port `8501` belongs to this legacy client only; it is not the port used by the current Next.js v0.2 frontend or the checked-in development compose API.

For the current UI and API flow, use [`../v0.2/README.md`](../v0.2/README.md).