// AETHER-GNC Mission Control UI Controller
let apiBase = window.location.origin.startsWith("http") ? window.location.origin : "http://127.0.0.1:8000";
document.getElementById("backend-url").value = apiBase;
let catalog = [];
let currentStack = [];

document.querySelectorAll(".tab-btn").forEach((btn) => {
  btn.addEventListener("click", () => {
    document.querySelectorAll(".tab-btn, .tab-panel").forEach((el) => el.classList.remove("active"));
    btn.classList.add("active");
    document.getElementById("tab-" + btn.dataset.tab).classList.add("active");
    window.dispatchEvent(new Event("resize"));
  });
});

document.getElementById("btn-connect").addEventListener("click", () => {
  apiBase = document.getElementById("backend-url").value.replace(/\/$/, "");
  loadCatalog();
});

async function loadCatalog() {
  try {
    const res = await fetch(`${apiBase}/api/parts`);
    const data = await res.json();
    catalog = data.parts || [];
    const palette = document.getElementById("parts-palette");
    palette.innerHTML = "";
    catalog.forEach((p) => {
      const div = document.createElement("div");
      div.className = "part-item";
      div.innerHTML = `<span>${p.name}</span><span class="part-cat">${p.category}</span>`;
      div.onclick = () => {
        currentStack.push(p);
        syncStack();
      };
      palette.appendChild(div);
    });
    if (currentStack.length === 0 && catalog.length > 0) {
      const defaults = ["nosecone_aero", "payload_bay_std", "tank_cryo_med", "rcs_pod_n2", "tvc_actuator_2axis", "engine_methalox_tvc", "landing_legs_quad"];
      currentStack = defaults.map((id) => catalog.find((x) => x.id === id)).filter(Boolean);
      syncStack();
    }
  } catch (e) {
    console.warn("Backend not reachable yet:", e);
  }
}

async function syncStack() {
  const stackEl = document.getElementById("vehicle-stack");
  stackEl.innerHTML = "";
  currentStack.forEach((p, idx) => {
    const div = document.createElement("div");
    div.className = "part-item";
    div.innerHTML = `<span>${p.name}</span><span style="color:#f87171">✕</span>`;
    div.onclick = () => {
      currentStack.splice(idx, 1);
      syncStack();
    };
    stackEl.appendChild(div);
  });

  if (currentStack.length === 0) {
    if (window.renderKspRocket) window.renderKspRocket([], 0);
    return;
  }

  const res = await fetch(`${apiBase}/api/vehicle/assemble`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({
      part_ids: currentStack.map((p) => p.id),
      payload_mass_kg: parseFloat(document.getElementById("payload-mass").value || 1200),
    }),
  });
  const info = await res.json();
  document.getElementById("top-wet-mass").textContent = info.wet_mass_kg;
  document.getElementById("top-dry-mass").textContent = info.dry_mass_kg;
  const totalThrust = currentStack.reduce((acc, p) => acc + (p.max_thrust_n || 0), 0);
  const gBody = parseFloat(document.getElementById("us-g0")?.value || 9.81);
  document.getElementById("top-twr").textContent = info.wet_mass_kg > 0 ? (totalThrust / (info.wet_mass_kg * gBody)).toFixed(2) : "--";
  document.getElementById("mission-output").textContent = JSON.stringify(info, null, 2);
  if (window.renderKspRocket) window.renderKspRocket(currentStack, info.z_cg_m);
}

document.getElementById("btn-clear-stack").addEventListener("click", () => {
  currentStack = [];
  syncStack();
});

document.getElementById("btn-solve-mission").addEventListener("click", async () => {
  const payload = {
    target_body: document.getElementById("target-body").value,
    payload_mass_kg: parseFloat(document.getElementById("payload-mass").value || 1200),
  };
  const res = await fetch(`${apiBase}/api/mission/size`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(payload),
  });
  const data = await res.json();
  document.getElementById("top-dv").textContent = data.delta_v_descent_m_s;
  currentStack = data.recommended_parts_list.map((id) => catalog.find((x) => x.id === id)).filter(Boolean);
  syncStack();
});

// Universe Sandbox Sliders
["us-g0", "us-rad", "us-rho", "us-sh", "us-wind"].forEach((id) => {
  document.getElementById(id).addEventListener("input", () => {
    const g0 = parseFloat(document.getElementById("us-g0").value);
    const rad = parseFloat(document.getElementById("us-rad").value);
    const rho = parseFloat(document.getElementById("us-rho").value);
    const sh = parseFloat(document.getElementById("us-sh").value);
    const wind = parseFloat(document.getElementById("us-wind").value);
    document.getElementById("val-g0").textContent = g0;
    document.getElementById("val-rad").textContent = rad;
    document.getElementById("val-rho").textContent = rho;
    document.getElementById("val-sh").textContent = sh;
    document.getElementById("val-wind").textContent = wind;
    if (window.updateUniversePlanet) window.updateUniversePlanet(rad, rho, document.getElementById("us-preset").value);
  });
});

document.getElementById("btn-solve-stk").addEventListener("click", async () => {
  const dest = document.getElementById("stk-dest").value;
  const res = await fetch(`${apiBase}/api/stk/transfer?origin=Earth&destination=${dest}`);
  const data = await res.json();
  document.getElementById("stk-output").textContent = data.gmat_script;
});

document.getElementById("btn-start-sim").addEventListener("click", () => {
  const wsUrl = apiBase.replace(/^http/, "ws") + "/ws/sim";
  const ws = new WebSocket(wsUrl);
  ws.onopen = () =>
    ws.send(
      JSON.stringify({
        target_body: document.getElementById("target-body").value,
        part_ids: currentStack.map((p) => p.id),
      })
    );
  ws.onmessage = (ev) => {
    const frame = JSON.parse(ev.data);
    document.getElementById("hud-alt").textContent = frame.r[2].toFixed(1);
    document.getElementById("hud-vz").textContent = frame.v[2].toFixed(1);
    document.getElementById("hud-fuel").textContent = frame.fuel_pct;
    document.getElementById("hud-rcs").textContent = frame.rcs_pct;
    if (window.updateLandingFrame) window.updateLandingFrame(frame);
  };
});

loadCatalog();
