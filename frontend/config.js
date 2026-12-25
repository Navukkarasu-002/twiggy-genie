// Default frontend runtime configuration.
// When launched with `python serve.py`, /config.js is generated dynamically from frontend/.env (API_BASE_URL).
window.__TWIGGY_CONFIG__ = {
  API_BASE_URL: "http://" + (location.hostname || "localhost") + ":8000"
};
