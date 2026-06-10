/* Archivo de fauna — lógica de búsqueda (JavaScript vanilla, sin frameworks).
 *
 * Si la página se sirve desde FastAPI (http://localhost:8000) las rutas
 * relativas funcionan directamente. Si se abre como archivo local
 * (file://...), se usa http://localhost:8000 como base del API.
 */

const API_BASE = window.location.protocol === "file:" ? "http://localhost:8000" : "";

const form = document.getElementById("search-form");
const queryInput = document.getElementById("query");
const topKSelect = document.getElementById("top-k");
const button = document.getElementById("search-button");

const statusEl = document.getElementById("status");
const errorEl = document.getElementById("error");
const emptyEl = document.getElementById("empty");
const resultsEl = document.getElementById("results");

function setState({ loading = null, error = null, empty = false } = {}) {
  statusEl.hidden = loading === null;
  if (loading !== null) statusEl.textContent = loading;

  errorEl.hidden = error === null;
  if (error !== null) errorEl.textContent = error;

  emptyEl.hidden = !empty;
  button.disabled = loading !== null;
}

function renderResults(results) {
  resultsEl.innerHTML = "";

  for (const item of results) {
    const card = document.createElement("article");
    card.className = "specimen";

    const img = document.createElement("img");
    img.src = `${API_BASE}${item.image_url}`;
    img.alt = `${item.animal} — ${item.filename}`;
    img.loading = "lazy";

    const tag = document.createElement("div");
    tag.className = "tag";

    const animal = document.createElement("span");
    animal.className = "animal";
    animal.textContent = item.animal;

    const score = document.createElement("span");
    score.className = "score";
    score.textContent = item.score.toFixed(3);

    tag.append(animal, score);

    const filename = document.createElement("div");
    filename.className = "filename";
    filename.textContent = item.filename;
    filename.title = item.relative_path;

    // Regla de similitud: ancho proporcional al score (acotado a [0, 1]).
    const rule = document.createElement("div");
    rule.className = "rule";
    const fill = document.createElement("div");
    fill.className = "fill";
    fill.style.width = `${Math.max(0, Math.min(1, item.score)) * 100}%`;
    rule.appendChild(fill);

    card.append(img, tag, filename, rule);
    resultsEl.appendChild(card);
  }
}

async function search(query, topK) {
  setState({ loading: "Consultando el archivo…" });
  resultsEl.innerHTML = "";

  try {
    const response = await fetch(`${API_BASE}/search`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ query, top_k: topK }),
    });

    if (!response.ok) {
      let detail = `Error ${response.status} del servidor.`;
      try {
        const body = await response.json();
        if (body.detail) detail = body.detail;
      } catch (_) { /* cuerpo no JSON: usamos el mensaje genérico */ }
      throw new Error(detail);
    }

    const data = await response.json();

    if (!data.results || data.results.length === 0) {
      setState({ empty: true });
      return;
    }

    setState();
    renderResults(data.results);
  } catch (err) {
    const message =
      err instanceof TypeError
        ? "No se pudo conectar con el backend. ¿Está FastAPI en marcha en el puerto 8000?"
        : err.message;
    setState({ error: message });
  }
}

form.addEventListener("submit", (event) => {
  event.preventDefault();
  const query = queryInput.value.trim();
  if (!query) return;
  search(query, parseInt(topKSelect.value, 10));
});
