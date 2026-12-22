"use strict";
// Frontend (PH4–PH6): chụp ảnh, kết quả + trò chuyện, theo dõi. JS thuần, không cần build.

const TYPE_NAMES = { comedone: "Nhân mụn", papule: "Sẩn viêm", pustule: "Mụn mủ", nodule: "Nốt/nang", dark_spot: "Vết thâm", lesion: "Tổn thương" };
const REGION_NAMES = { tran: "Trán", ma_trai: "Má trái", ma_phai: "Má phải", mui: "Mũi", cam: "Cằm" };
const SEVERITY_NAMES = { nhe: "Nhẹ", trung_binh: "Trung bình", nang: "Nặng", rat_nang: "Rất nặng" };
const ACNE_NAMES = { mun_trung_ca: "Mụn trứng cá", mun_nam: "Mụn nấm", viem_nang_long: "Viêm nang lông", mun_corticoid: "Mụn do corticoid/kem trộn",
  rosacea: "Rosacea (trứng cá đỏ)", mun_ke: "Mụn kê", mun_thit: "Mụn thịt", mun_coc: "Mụn cóc", khac: "Tình trạng khác" };
const STATUS = { cai_thien: ["Cải thiện", "ok"], on_dinh: ["Ổn định", ""], khong_dap_ung: ["Không đáp ứng", "warn"], xau_di: ["Xấu đi", "stop"] };
const SCREEN_NOTES = ["sot", "sung_lan", "seo", "ram_long_kinh_nguyet"];
const UNIFORM = Object.fromEntries(Object.keys(ACNE_NAMES).map(k => [k, 1]));
const CLINIC_URL = "https://www.google.com/maps/search/ph%C3%B2ng+kh%C3%A1m+da+li%E1%BB%85u";
const DISCLAIMER = "Kết quả chỉ mang tính tham khảo, không thay thế chẩn đoán của bác sĩ. Hãy đến khám bác sĩ da liễu để được tư vấn và điều trị.";

const $view = document.getElementById("view");
const render = (...kids) => $view.replaceChildren(...kids.flat().filter(k => k != null && k !== false));
const state = { uid: null, tab: "chup", scan: null, stream: null, health: null };

// ---------- tiện ích ----------
function el(tag, attrs = {}, ...kids) {
  const e = document.createElement(tag);
  for (const [k, v] of Object.entries(attrs)) {
    if (k === "class") e.className = v;
    else if (k.startsWith("on")) e.addEventListener(k.slice(2), v);
    else if (v !== false && v != null) e.setAttribute(k, v === true ? "" : v);
  }
  for (const k of kids.flat()) if (k != null && k !== false) e.append(k.nodeType ? k : String(k));
  return e;
}
const pct = x => Math.round(x * 100) + "%";
const fmtDate = s => new Date(s).toLocaleDateString("vi-VN", { day: "2-digit", month: "2-digit", year: "numeric" });

async function api(path, { method = "GET", json, form, raw } = {}) {
  const headers = {};
  if (state.uid) headers["X-User"] = state.uid;
  let body;
  if (json !== undefined) { headers["Content-Type"] = "application/json"; body = JSON.stringify(json); }
  if (form) body = form;
  const r = await fetch(path, { method, headers, body });
  if (r.status === 401 && path !== "/api/users") { localStorage.removeItem("uid"); state.uid = null; await ensureUser(); return api(path, { method, json, form, raw }); }
  if (!r.ok) {
    const detail = (await r.json().catch(() => ({}))).detail;
    const err = new Error(typeof detail === "string" ? detail : (detail?.issues?.map(i => i.message).join(" ") || "Lỗi " + r.status));
    err.status = r.status; err.detail = detail;
    throw err;
  }
  return raw ? r : r.json();
}
async function ensureUser() {
  state.uid = localStorage.getItem("uid");
  if (!state.uid) { state.uid = (await api("/api/users", { method: "POST" })).id; localStorage.setItem("uid", state.uid); }
}
async function imageUrl(scanId) {
  const r = await api(`/api/scans/${scanId}/image`, { raw: true });
  return URL.createObjectURL(await r.blob());
}
function stopCamera() { state.stream?.getTracks().forEach(t => t.stop()); state.stream = null; }

function go(tab) {
  stopCamera();
  state.tab = tab;
  document.querySelectorAll(".tabs button").forEach(b => b.dataset.tab === tab ? b.setAttribute("aria-current", "page") : b.removeAttribute("aria-current"));
  window.scrollTo(0, 0);
  ({ chup: showCapture, ketqua: showResult, theodoi: showTracking })[tab]();
}
document.querySelectorAll(".tabs button").forEach(b => b.addEventListener("click", () => go(b.dataset.tab)));

function banner() {
  const m = state.health?.modules || {};
  const fake = [m.m1_m2 === "gia" && "M1/M2", m.m3 === "gia" && "M3"].filter(Boolean);
  const msgs = [];
  if (fake.length) msgs.push(`Đang dùng dữ liệu giả cho ${fake.join(", ")} (chưa có trọng số).`);
  if (m.reader === "tat") msgs.push("Chưa bật model đọc chữ: trả lời bằng nút bấm.");
  const b = document.getElementById("banner");
  b.hidden = !msgs.length; b.textContent = msgs.join(" ");
}

// ---------- màn 1: chụp ảnh (PH4) ----------
function showCapture() {
  const due = reminderDue();
  const onTreat = el("input", { type: "checkbox", id: "treat" });
  const preview = el("div", { class: "cam" }, el("div", { class: "guide" }));
  const status = el("div");
  const fileCam = el("input", { type: "file", accept: "image/*", capture: "user", hidden: true });
  const fileLib = el("input", { type: "file", accept: "image/*", hidden: true });
  let blob = null;

  const setBlob = b => {
    stopCamera(); blob = b;
    const img = el("img", { alt: "Ảnh vừa chụp" }); img.src = URL.createObjectURL(b);
    preview.replaceChildren(img, el("div", { class: "guide" }));
    status.replaceChildren(el("p", { class: "spin" }, "Đang kiểm tra chất lượng ảnh…"));
    const f = new FormData(); f.append("image", b, "anh.jpg");
    api("/api/quality", { method: "POST", form: f }).then(q => {
      status.replaceChildren(q.ok
        ? el("p", { class: "pill ok" }, "Ảnh đạt yêu cầu")
        : el("div", {}, el("p", { class: "pill warn" }, "Nên chụp lại"), el("ul", { class: "issues" }, q.issues.map(i => el("li", {}, i.message)))));
      actions.replaceChildren(
        el("button", { class: q.ok ? "primary" : "", onclick: analyze }, "Phân tích ảnh này"),
        el("button", { class: q.ok ? "" : "primary", onclick: showCapture }, "Chụp lại"));
    }).catch(e => status.replaceChildren(el("p", { class: "err" }, e.message)));
  };
  const analyze = async () => {
    actions.replaceChildren();
    status.replaceChildren(el("p", { class: "spin" }, "Đang phân tích ảnh (khoảng 10–30 giây)…"));
    const f = new FormData(); f.append("image", blob, "anh.jpg"); f.append("on_treatment", onTreat.checked ? "true" : "false");
    try {
      state.scan = await api("/api/scans", { method: "POST", form: f });
      state.chat = null;
      setReminderFrom(state.scan.created);
      go("ketqua");
    } catch (e) {
      const issues = e.detail?.issues;
      status.replaceChildren(el("p", { class: "err" }, issues ? "Ảnh chưa dùng được:" : "Lỗi: " + e.message),
        issues ? el("ul", { class: "issues" }, issues.map(i => el("li", {}, i.message))) : null);
      actions.replaceChildren(el("button", { class: "primary", onclick: showCapture }, "Chụp lại"));
    }
  };
  fileCam.addEventListener("change", () => fileCam.files[0] && setBlob(fileCam.files[0]));
  fileLib.addEventListener("change", () => fileLib.files[0] && setBlob(fileLib.files[0]));

  const liveOk = !!(navigator.mediaDevices?.getUserMedia && window.isSecureContext);
  const actions = el("div", { class: "row" });
  const startLive = async () => {
    try {
      state.stream = await navigator.mediaDevices.getUserMedia({ video: { facingMode: "user", width: { ideal: 1920 }, height: { ideal: 1440 } }, audio: false });
      const v = el("video", { autoplay: true, playsinline: true, muted: true }); v.srcObject = state.stream;
      preview.replaceChildren(v, el("div", { class: "guide" }));
      actions.replaceChildren(el("button", { class: "primary", onclick: () => {
        const c = el("canvas"); c.width = v.videoWidth; c.height = v.videoHeight;
        c.getContext("2d").drawImage(v, 0, 0);  // ảnh lưu không lật gương: trái/phải đúng với mặt thật
        c.toBlob(b => setBlob(b), "image/jpeg", 0.92);
      } }, "Chụp"), el("button", { onclick: () => fileLib.click() }, "Chọn ảnh có sẵn"));
    } catch { actions.replaceChildren(fallbackButtons()); }
  };
  const fallbackButtons = () => el("div", { class: "row" },
    el("button", { class: "primary", onclick: () => fileCam.click() }, "Mở camera"),
    el("button", { onclick: () => fileLib.click() }, "Chọn ảnh có sẵn"));
  actions.append(liveOk ? el("button", { class: "primary", onclick: startLive }, "Bật camera") : fallbackButtons());
  if (liveOk) actions.append(el("button", { onclick: () => fileLib.click() }, "Chọn ảnh có sẵn"));

  render(
    due ? el("div", { class: "card" }, el("p", { class: "pill warn" }, "Đến lúc chụp lại để theo dõi"), el("p", { class: "muted" }, "Chụp cùng chỗ, cùng ánh sáng như lần trước để so sánh chính xác hơn.")) : null,
    el("div", { class: "card" },
      el("h2", {}, "Chụp ảnh khuôn mặt"),
      el("ul", { class: "tips" },
        el("li", {}, "Nhìn thẳng, để cả khuôn mặt nằm trong khung tròn."),
        el("li", {}, "Đứng gần cửa sổ, ánh sáng đều, không dùng đèn flash."),
        el("li", {}, "Bỏ kính, vén tóc khỏi trán, không trang điểm.")),
      el("p", { class: "muted" }, "Ảnh chỉ lưu trên máy chủ của nhóm, không có tên, đã bỏ thông tin vị trí. Bạn xóa được bất cứ lúc nào ở mục Theo dõi.")),
    preview, status,
    el("label", { class: "check" }, onTreat, el("span", {}, "Mình đang điều trị mụn (dùng để đánh giá diễn tiến)")),
    actions, fileCam, fileLib);
}

// ---------- màn 2: kết quả + trò chuyện (PH5) ----------
async function drawPhoto(scan, canvas) {
  const img = new Image();
  img.src = await imageUrl(scan.id);
  await img.decode();
  canvas.width = img.naturalWidth; canvas.height = img.naturalHeight;
  const g = canvas.getContext("2d");
  g.drawImage(img, 0, 0);
  const css = getComputedStyle(document.documentElement);
  g.lineWidth = Math.max(2, canvas.width / 400);
  for (const l of [...scan.vision.lesions, ...(scan.vision.dark_spots || [])]) {
    g.strokeStyle = css.getPropertyValue("--" + l.type).trim() || "#2f6fde";
    const [x0, y0, x1, y1] = l.box, pad = g.lineWidth * 2;
    g.strokeRect(x0 - pad, y0 - pad, x1 - x0 + 2 * pad, y1 - y0 + 2 * pad);
  }
}
function bars(items) {
  return el("div", { class: "bars" }, items.map(([name, p]) => el("div", {}, el("span", {}, name), el("span", {}, pct(p)),
    el("div", { class: "bar" }, el("span", { style: `width:${pct(p)}` })))));
}

async function showResult() {
  if (!state.scan) {
    const all = await api("/api/scans").catch(() => []);
    state.scan = all.at(-1) || null;
    if (state.scan?.dialogue) state.chat = null;
  }
  const s = state.scan;
  if (!s) { render(el("div", { class: "card" }, el("p", {}, "Chưa có ảnh nào."), el("button", { class: "primary", onclick: () => go("chup") }, "Chụp ảnh"))); return; }
  const v = s.vision;
  const active = Object.values(v.counts_by_type).reduce((a, b) => a + b, 0);
  const canvas = el("canvas", { role: "img", "aria-label": `Ảnh khuôn mặt, đánh dấu ${active} tổn thương` });
  const shownTypes = Object.keys(v.counts_by_type).concat(v.dark_spots?.length ? ["dark_spot"] : []);
  const sev = v.severity_set.length > 1 ? v.severity_set.map(k => SEVERITY_NAMES[k]).join(" – ") : SEVERITY_NAMES[v.severity];
  const types = Object.entries(v.acne_type_probs || {}).filter(([, p]) => p >= 0.05);

  render(
    el("div", { class: "card" },
      el("div", { class: "row" }, el("h2", {}, "Kết quả ảnh"), el("span", { class: "muted" }, fmtDate(s.created))),
      el("div", { class: "photo" }, canvas),
      el("div", { class: "legend" }, shownTypes.map(t => el("span", { style: `--c:var(--${t})` }, TYPE_NAMES[t] || t))),
      el("h3", {}, "Mức độ mụn trứng cá (ước tính)"),
      el("p", {}, el("span", { class: "pill" + (["nang", "rat_nang"].includes(v.severity) ? " warn" : "") }, sev),
        v.severity_set.length > 1 ? el("span", { class: "muted" }, "  Ảnh chưa đủ rõ để chọn một mức.") : null),
      el("div", { class: "stats" },
        el("div", { class: "stat" }, el("b", {}, active), "tổn thương"),
        Object.entries(v.counts_by_type).map(([k, n]) => el("div", { class: "stat" }, el("b", {}, n), TYPE_NAMES[k] || k)),
        v.dark_spots?.length ? el("div", { class: "stat" }, el("b", {}, v.dark_spots.length), "vết thâm") : null),
      el("h3", {}, "Theo vùng"),
      el("p", {}, Object.entries(v.counts_by_region).map(([k, n]) => `${REGION_NAMES[k] || k}: ${n}`).join(" · ")),
      types.length ? [el("h3", {}, "Loại mụn có thể gặp (từ ảnh)"), bars(types.map(([k, p]) => [ACNE_NAMES[k] || k, p])),
        el("p", { class: "muted" }, "Trợ lý sẽ hỏi thêm vài câu để phân biệt rõ hơn.")] :
        el("p", { class: "muted" }, active ? "" : "Ảnh không thấy tổn thương rõ. Nếu bạn vẫn thấy mụn, hãy chụp gần hơn, đủ sáng."),
      el("p", { class: "disclaimer" }, v.disclaimer || DISCLAIMER),
      el("div", { class: "row" }, el("a", { class: "btn", href: CLINIC_URL, target: "_blank", rel: "noopener" }, "Tìm phòng khám da liễu gần đây"))),
    el("div", { class: "card", id: "chat" }, el("h2", {}, "Trò chuyện với trợ lý"), el("div", { id: "log" }), el("div", { id: "turn" })));
  drawPhoto(s, canvas).catch(() => {});
  startChat(s, active);
}

// ----- hội thoại: /dialogue/read + /dialogue/step của Khoa -----
function startChat(scan, active) {
  const $log = document.getElementById("log"), $turn = document.getElementById("turn");
  let talked = false;  // chỉ tự cuộn sau khi người dùng đã trả lời, để lúc đầu họ xem kết quả ảnh
  const show = (...k) => { $turn.replaceChildren(...k); if (talked) $turn.scrollIntoView({ behavior: "smooth", block: "end" }); };
  const bot = t => $log.append(el("div", { class: "bubble bot" }, t));
  const me = t => { talked = true; $log.append(el("div", { class: "bubble me" }, t)); };
  const probs = Object.keys(scan.vision.acne_type_probs || {}).length ? scan.vision.acne_type_probs : UNIFORM;
  const req = { acne_type_probs: probs, counts_by_type: scan.vision.counts_by_type, facts: {}, screening: null, reported: [], asked: 0 };
  const reader = state.health?.modules?.reader === "that";
  if (scan.dialogue?.result?.done) {  // đã trò chuyện cho lần chụp này: hiện lại kết quả
    Object.assign(req, scan.dialogue);
    return finish(scan.dialogue.result, true);
  }
  bot(reader ? "Bạn có thể trả lời bằng nút bấm hoặc gõ như khi nhắn tin." : "Bạn trả lời bằng nút bấm nhé.");
  next();

  async function next() {
    show(el("p", { class: "spin" }, "Đang tính…"));
    let r;
    try { r = await api("/dialogue/step", { method: "POST", json: req }); }
    catch (e) { show(el("p", { class: "err" }, e.message), el("button", { onclick: next }, "Thử lại")); return; }
    r.done ? finish(r) : ask(r);
  }
  function ask(r) {
    bot(r.next_question);
    const card = el("div");
    if (r.multi_select) {
      const boxes = r.options.map(o => [o, el("input", { type: "checkbox", checked: (r.checked || []).includes(o.id) })]);
      if ((r.checked || []).length) card.append(el("p", { class: "muted" }, "Ảnh có thể có nốt lớn nên mình tick sẵn. Nếu không đúng, bạn bỏ tick."));
      card.append(...boxes.map(([o, b]) => el("label", { class: "check" }, b, el("span", {}, o.label))),
        el("button", { class: "primary", onclick: () => {
          const picks = boxes.filter(([, b]) => b.checked);
          me(picks.length ? picks.map(([o]) => o.label).join("; ") : "Không có dấu hiệu nào");
          req.screening = picks.map(([o]) => o.id); next();
        } }, "Xác nhận"));
    } else {
      card.append(el("div", { class: "row" }, r.options.map(o => el("button", { onclick: () => {
        me(o.label); req.facts[r.question_id] = o.id; req.asked++; next();
      } }, o.label))));
    }
    if (reader) {
      const box = el("input", { type: "text", maxlength: 1000, placeholder: "…hoặc gõ câu trả lời" });
      const send = () => box.value.trim() && readText(box.value.trim(), r.multi_select ? null : r.question_id);
      box.addEventListener("keydown", e => e.key === "Enter" && send());
      card.append(el("div", { class: "row", style: "margin-top:8px;flex-wrap:nowrap" }, box, el("button", { onclick: send }, "Gửi")));
    }
    show(card);
  }
  async function readText(message, qid) {
    me(message);
    show(el("p", { class: "spin" }, "Đang đọc câu trả lời (có thể mất 10–20 giây)…"));
    let r;
    try { r = await api("/dialogue/read", { method: "POST", json: { message, question_id: qid } }); }
    catch { r = { understood: [] }; }
    if (!r.understood.length) { bot("Mình chưa hiểu ý này, bạn bấm nút giúp mình nhé."); return next(); }
    bot("Mình hiểu như dưới đây. Ý nào sai thì bạn bỏ tick giúp mình.");
    const rows = r.understood.map(u => [u, el("input", { type: "checkbox", checked: true })]);
    show(el("div", {},
      rows.map(([u, b]) => el("label", { class: "check" }, b, el("span", {}, u.label + " → ", el("b", {}, u.value_label)))),
      el("button", { class: "primary", onclick: () => {
        const kept = rows.filter(([, b]) => b.checked).map(([u]) => u);
        const ids = Object.fromEntries(kept.map(u => [u.id, u.value]));
        for (const u of kept) if (u.id in r.facts) req.facts[u.id] = u.value;
        const flags = SCREEN_NOTES.filter(k => ids[k] === "co");
        if (ids.mun_boc === "co" && ids.dau === "co") flags.push("not_sung_dau");
        req.reported = [...new Set([...req.reported, ...flags])];
        if (qid) req.asked++;
        me(kept.length ? kept.map(u => "✓ " + u.label + " → " + u.value_label).join("\n") : "Không ý nào đúng");
        next();
      } }, "Dùng các ý đã tick")));
  }
  function finish(r, replay) {
    if (!replay) api(`/api/scans/${scan.id}/dialogue`, { method: "PUT", json: { ...req, result: r } }).catch(() => {});
    const box = el("div");
    if (r.red_flag) box.append(el("p", { class: "flag" }, "Bạn nên đi khám sớm"));
    else if (r.possibilities?.length) box.append(el("h3", {}, "Sau khi trò chuyện"), bars(r.possibilities.map(p => [p.name, p.prob])));
    box.append(el("p", { class: "answer" }, r.answer));
    if (r.citations?.length) box.append(el("p", { class: "muted" }, "Nguồn: ",
      r.citations.map(c => el("span", {}, `[${c.n}] `, el("a", { href: c.url, target: "_blank", rel: "noopener" }, c.source), " "))));
    $log.append(box);
    if (r.red_flag) { show(el("a", { class: "btn primary", href: CLINIC_URL, target: "_blank", rel: "noopener" }, "Tìm phòng khám da liễu")); return; }
    const q = el("input", { type: "text", maxlength: 500, placeholder: "Hỏi thêm, ví dụ: nên rửa mặt mấy lần một ngày?" });
    const ask2 = async () => {
      const t = q.value.trim(); if (!t) return;
      me(t); q.value = "";
      try { const a = await api("/dialogue/step", { method: "POST", json: { ...req, question: t } }); bot(a.answer); }
      catch (e) { bot("Lỗi: " + e.message); }
    };
    q.addEventListener("keydown", e => e.key === "Enter" && ask2());
    show(el("div", { class: "row", style: "flex-wrap:nowrap" }, q, el("button", { onclick: ask2 }, "Hỏi")),
      el("div", { class: "row", style: "margin-top:8px" }, el("button", { onclick: () => go("theodoi") }, "Xem theo dõi")));
  }
}

// ---------- màn 3: theo dõi (PH6) ----------
function chart(points) {
  const W = 600, H = 200, P = 30;
  const max = Math.max(5, ...points.map(p => p.active));
  const t0 = new Date(points[0].created).getTime(), t1 = new Date(points.at(-1).created).getTime();
  const x = p => points.length === 1 ? W / 2 : P + (new Date(p.created).getTime() - t0) / Math.max(t1 - t0, 1) * (W - 2 * P);
  const y = v => H - P - v / max * (H - 2 * P);
  const ns = "http://www.w3.org/2000/svg";
  const s = (tag, a) => { const e = document.createElementNS(ns, tag); for (const [k, v] of Object.entries(a)) e.setAttribute(k, v); return e; };
  const svg = s("svg", { viewBox: `0 0 ${W} ${H}`, role: "img", "aria-label": "Số tổn thương theo thời gian" });
  for (const v of [0, Math.round(max / 2), max]) {
    svg.append(s("line", { x1: P, x2: W - P / 2, y1: y(v), y2: y(v), stroke: "#e3e6eb" }));
    const t = s("text", { x: 4, y: y(v) + 4 }); t.textContent = v; svg.append(t);
  }
  svg.append(s("polyline", { points: points.map(p => `${x(p)},${y(p.active)}`).join(" "), fill: "none", stroke: "#2f6fde", "stroke-width": 2.5 }));
  points.forEach((p, i) => {
    svg.append(s("circle", { cx: x(p), cy: y(p.active), r: 4.5, fill: "#2f6fde" }));
    if (i === 0 || i === points.length - 1 || points.length <= 6) {
      const t = s("text", { x: x(p), y: H - 8, "text-anchor": "middle" }); t.textContent = fmtDate(p.created).slice(0, 5); svg.append(t);
    }
  });
  return el("div", { class: "chart" }, svg);
}
async function showTracking() {
  render(el("p", { class: "spin" }, "Đang so sánh các lần chụp…"));
  let prog;
  try { prog = await api("/api/progress"); }
  catch (e) { render(el("p", { class: "err" }, e.message)); return; }
  const pts = prog.points;
  const every = Number(localStorage.getItem("remindDays") || 14);
  const sel = el("select", { "aria-label": "Nhắc chụp lại sau" }, [7, 14, 30].map(d => el("option", { value: d, selected: d === every }, `${d} ngày`)));
  sel.addEventListener("change", () => { localStorage.setItem("remindDays", sel.value); if (pts.length) setReminderFrom(pts.at(-1).created); });
  const last = pts.at(-1)?.comparison;
  const timeline = el("div", { class: "timeline" });
  render(
    el("div", { class: "card" }, el("h2", {}, "Diễn tiến"),
      pts.length ? chart(pts) : el("p", {}, "Chưa có ảnh nào. Chụp ảnh đầu tiên làm mốc."),
      pts.length > 1 && last ? el("div", {},
        el("p", {}, "Lần gần nhất so với lần đầu: ", el("span", { class: "pill " + (STATUS[last.status]?.[1] || "") }, STATUS[last.status]?.[0] || "Chưa so được")),
        el("p", { class: "muted" }, [...(last.reasons || []), ...(last.warnings || [])].join(" · "))) :
        pts.length === 1 ? el("p", { class: "muted" }, "Cần ít nhất 2 lần chụp để so sánh. Ảnh đầu tiên là mốc.") : null),
    el("div", { class: "card" }, el("h2", {}, "Ảnh theo ngày"), timeline),
    el("div", { class: "card" }, el("h2", {}, "Nhắc chụp lại"),
      el("div", { class: "row", style: "flex-wrap:nowrap" }, el("span", {}, "Sau"), sel),
      el("p", { class: "muted" }, reminderText()),
      el("div", { class: "row" },
        el("button", { onclick: exportReport, disabled: !pts.length }, "Xuất báo cáo"),
        el("button", { class: "danger", onclick: deleteAll }, "Xóa toàn bộ dữ liệu của mình"))),
    el("p", { class: "disclaimer" }, "Theo dõi dựa trên ảnh, có thể sai khi ánh sáng hoặc góc chụp khác nhau. " + DISCLAIMER));
  for (const p of [...pts].reverse()) {
    const img = el("img", { alt: "Ảnh ngày " + fmtDate(p.created) });
    const c = p.comparison;
    timeline.append(el("div", { class: "shot" }, img, el("div", {},
      el("b", {}, fmtDate(p.created)), el("br"), `${p.active} tổn thương · ${SEVERITY_NAMES[p.severity] || ""}`, el("br"),
      p.id === prog.baseline ? el("span", { class: "pill" }, "Mốc") : c?.status ? el("span", { class: "pill " + STATUS[c.status][1] }, STATUS[c.status][0]) : null,
      el("div", { class: "row", style: "padding:4px 0 0" },
        el("button", { onclick: async () => { state.scan = await api(`/api/scans/${p.id}`); go("ketqua"); } }, "Xem"),
        el("button", { class: "danger", onclick: async () => { if (confirmDelete("lần chụp này")) { await api(`/api/scans/${p.id}`, { method: "DELETE" }); if (state.scan?.id === p.id) state.scan = null; showTracking(); } } }, "Xóa")))));
    imageUrl(p.id).then(u => img.src = u).catch(() => {});
  }
}
function confirmDelete(what) { return window.confirm(`Xóa ${what}? Không khôi phục được.`); }
async function exportReport() {
  const r = await api("/api/report", { raw: true });
  const url = URL.createObjectURL(new Blob([await r.text()], { type: "text/html" }));
  window.open(url, "_blank");
}
async function deleteAll() {
  if (!confirmDelete("toàn bộ ảnh và kết quả của bạn")) return;
  await api("/api/users/me", { method: "DELETE" });
  localStorage.clear(); state.uid = null; state.scan = null;
  await ensureUser(); go("chup");
}

// ----- nhắc chụp lại (lưu trên trình duyệt) -----
function setReminderFrom(created) {
  const d = new Date(created); d.setDate(d.getDate() + Number(localStorage.getItem("remindDays") || 14));
  localStorage.setItem("remindAt", d.toISOString());
}
function reminderDue() { const t = localStorage.getItem("remindAt"); return t && new Date(t) <= new Date(); }
function reminderText() {
  const t = localStorage.getItem("remindAt");
  return t ? `Lần chụp tiếp theo: ${fmtDate(t)}. Khi mở ứng dụng từ ngày đó, bạn sẽ thấy lời nhắc.` : "Chụp ảnh đầu tiên để bắt đầu theo dõi.";
}

// ---------- khởi động ----------
(async () => {
  try {
    await ensureUser();
    state.health = await api("/api/health");
    banner();
  } catch (e) { render(el("p", { class: "err" }, "Không kết nối được máy chủ: " + e.message)); return; }
  go("chup");
})();
