const APP_TZ = "Asia/Kolkata";

function getQueryParam(name) {
  return new URLSearchParams(window.location.search).get(name);
}

function escapeHtml(value) {
  if (value === null || value === undefined) return "";
  return String(value)
    .replaceAll("&", "&amp;")
    .replaceAll("<", "&lt;")
    .replaceAll(">", "&gt;")
    .replaceAll('"', "&quot;")
    .replaceAll("'", "&#39;");
}

function formatTime(isoString) {
  if (!isoString) return "";
  const d = new Date(isoString);
  if (Number.isNaN(d.getTime())) return String(isoString);
  return new Intl.DateTimeFormat("en-IN", {
    timeZone: APP_TZ,
    year: "numeric",
    month: "2-digit",
    day: "2-digit",
    hour: "2-digit",
    minute: "2-digit",
    second: "2-digit",
    hour12: false,
  }).format(d);
}

async function apiFetch(url, options = {}) {
  const opts = {
    credentials: "same-origin",
    ...options,
  };
  if (opts.body && typeof opts.body === "object" && !(opts.body instanceof FormData)) {
    opts.headers = { "Content-Type": "application/json", ...(opts.headers || {}) };
    opts.body = JSON.stringify(opts.body);
  }

  const res = await fetch(url, opts);
  if (res.status === 401 && !window.location.pathname.endsWith("/login.html")) {
    window.location.href = "login.html";
    throw new Error("Unauthorized");
  }

  const text = await res.text();
  let data = null;
  if (text) {
    try {
      data = JSON.parse(text);
    } catch {
      data = { detail: text };
    }
  }

  if (!res.ok) {
    throw new Error((data && data.detail) || `Request failed (${res.status})`);
  }
  return data;
}

async function requireAuth() {
  try {
    return await apiFetch("/api/me");
  } catch (err) {
    // If backend is not running yet during static HTML preview, do not break page rendering.
    console.warn("Auth check unavailable:", err.message);
    return null;
  }
}

function renderNav(activePage, caseId) {
  const nav = document.getElementById("navbar");
  if (!nav) return;

  const caseQuery = caseId ? `?case=${encodeURIComponent(caseId)}` : "";
  const links = [{ id: "cases", label: "Home", href: "case_new.html" }];
  if (caseId) {
    links.push(
      { id: "cameras", label: "Cameras", href: `cameras.html${caseQuery}` },
      { id: "query", label: "Query", href: `query.html${caseQuery}` },
      { id: "intermediate", label: "Intermediate", href: `intermediate.html${caseQuery}` },
      { id: "settings", label: "Settings", href: `settings.html${caseQuery}` }
    );
  }

  const linksHtml = links
    .map((item) => {
      const cls = item.id === activePage ? 'class="active"' : "";
      return `<a href="${item.href}" ${cls}>${item.label}</a>`;
    })
    .join("");

  nav.innerHTML = `
    <a href="case_new.html" class="brand">Multi-Camera Investigation</a>
    <div class="nav-links">
      ${linksHtml}
      <button type="button" class="nav-btn" id="logoutBtn">Logout</button>
    </div>
  `;

  const logoutBtn = document.getElementById("logoutBtn");
  if (logoutBtn) {
    logoutBtn.addEventListener("click", async () => {
      try {
        await apiFetch("/api/logout", { method: "POST" });
      } catch {
        // Redirect even if backend is not reachable yet.
      }
      window.location.href = "login.html";
    });
  }
}

