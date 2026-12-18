/* finmatch 화면 공통 도우미 (데모 모드 demo.js · 챗봇 모드 chat.js 가 같이 쓴다). 빌드 없이 그대로 쓰는 스크립트.
 * 전역 이름은 FM 하나만 만든다. 글은 모두 textContent 로만 넣는다 (innerHTML 에 데이터를 넣지 않는다).
 */
(() => {
  "use strict";

  const MAX_CHARS = 500;        // 손으로 쓴 질문 길이 한도 (서버 rag_bridge.MAX_QUESTION_CHARS 와 같게)
  // 서버가 위험 안내를 못 보냈을 때만 쓰는 글 (rag/verify.py 의 RISK_NOTICE 와 같은 문장)
  const FALLBACK_NOTICE = "이 답변은 검색된 상품 정보만으로 만든 참고용 안내이며 투자 권유가 아닙니다. 펀드는 예금자보호법에 따라 보호되지 않는 실적배당상품으로, 운용 결과에 따라 원금 손실이 생길 수 있습니다. 가입 전에 투자설명서와 집합투자규약을 확인하고, 판매회사에서 본인의 투자 성향에 맞는지 상담을 받으세요.";

  // 요소 만들기. 글은 textContent 로만 들어간다.
  function h(tag, attrs, ...children) {
    const el = document.createElement(tag);
    if (attrs) {
      for (const [k, v] of Object.entries(attrs)) {
        if (v === null || v === undefined || v === false) continue;
        if (k === "class") el.className = v;
        else if (k === "text") el.textContent = v;
        else if (k.startsWith("on")) el.addEventListener(k.slice(2), v);
        else el.setAttribute(k, v === true ? "" : v);
      }
    }
    for (const c of children.flat()) {
      if (c === null || c === undefined || c === false) continue;
      el.append(c instanceof Node ? c : document.createTextNode(String(c)));
    }
    return el;
  }

  // 답변 모델이 마크다운 기호 (**굵게**, # 제목, * 목록) 를 섞어 쓰면 글자 그대로 보이므로 화면에서만 떼어 낸다.
  const tidy = (t) => String(t || "")
    .replace(/\*\*/g, "")
    .replace(/^[ \t]*#{1,6}[ \t]*/gm, "")
    .replace(/^([ \t]*)[*-][ \t]+/gm, "$1• ");

  const blank = (v) => v === null || v === undefined || (typeof v === "string" && v.trim() === "");

  // 글칸 높이를 글에 맞춘다
  function autosize(el) {
    el.style.height = "auto";
    el.style.height = el.scrollHeight + "px";
  }

  async function getJSON(url, opts) {
    const res = await fetch(url, opts);
    if (!res.ok) throw await httpError(res);
    return res.json();
  }

  async function httpError(res) {
    const err = new Error("HTTP " + res.status);
    err.status = res.status;
    try { const j = await res.json(); if (typeof j.detail === "string") err.detail = j.detail; } catch { /* 본문 없음 */ }
    return err;
  }

  // 브라우저 저장소 (사생활 보호 창 등에서는 막힐 수 있어 늘 try 로 감싼다)
  const store = {
    get(k) { try { return localStorage.getItem(k); } catch { return null; } },
    set(k, v) { try { localStorage.setItem(k, v); } catch { /* 저장 못 해도 화면은 그대로 */ } },
    del(k) { try { localStorage.removeItem(k); } catch { /* 위와 같음 */ } },
  };

  // 데모 모드 → 챗봇 모드로 첫 질문 넘기기 (2026-12-07). 주소에 질문 글을 넣지 않고 이 탭의 sessionStorage 로만 넘긴다.
  // put: 넘길 수 있으면 true. take: 한 번 읽으면 바로 지운다 (새로 고침해도 다시 보내지 않게). 모양이 틀리면 null.
  const HANDOFF_KEY = "finmatch.handoff";
  const handoff = {
    put(question, questionId) {
      try {
        sessionStorage.setItem(HANDOFF_KEY, JSON.stringify({ question, question_id: questionId || null }));
        return true;
      } catch { return false; }
    },
    take() {
      let raw = null;
      try {
        raw = sessionStorage.getItem(HANDOFF_KEY);
        sessionStorage.removeItem(HANDOFF_KEY);
      } catch { return null; }
      if (!raw) return null;
      try {
        const v = JSON.parse(raw);
        if (!v || typeof v.question !== "string" || !v.question.trim()) return null;
        return { question: v.question, question_id: typeof v.question_id === "string" ? v.question_id : null };
      } catch { return null; }
    },
  };

  function riskMeter(grade) {
    const g = Number.isInteger(grade) && grade >= 1 && grade <= 6 ? grade : null;
    const filled = g ? 7 - g : 0;
    const segs = Array.from({ length: 6 }, (_, i) => h("i", { class: i < filled ? "on" : null }));
    return h("div", {
      class: g ? `meter g${g}` : "meter", role: "img",   // g1~g6: 등급별 막대 색 (app.css)
      "aria-label": g ? `위험도 ${g}등급, 6단계 중 1등급이 가장 위험` : "위험등급 정보 없음",
      title: g ? `위험도 ${g}등급 (1등급이 가장 높음)` : "위험등급 정보 없음",
    },
      h("span", { class: "ml", text: "위험도" }), segs,
      h("span", { class: g ? "mt" : "mt none", text: g ? `${g}등급` : "정보 없음" }));
  }

  const SVG = "http://www.w3.org/2000/svg";

  const chevron = () => {
    const svg = document.createElementNS(SVG, "svg");
    svg.setAttribute("viewBox", "0 0 16 16"); svg.setAttribute("width", "14"); svg.setAttribute("height", "14");
    const p = document.createElementNS(SVG, "path");
    p.setAttribute("d", "M4 6l4 4 4-4"); p.setAttribute("fill", "none"); p.setAttribute("stroke", "currentColor");
    p.setAttribute("stroke-width", "1.8"); p.setAttribute("stroke-linecap", "round"); p.setAttribute("stroke-linejoin", "round");
    svg.append(p);
    return svg;
  };

  // 카드 오른쪽 위 상품 유형 아이콘 (2026-12-05, 시안 D). 꾸밈용이라 aria-hidden, 마우스를 올리면 title 로 유형 이름이 보인다.
  // corpus (v3, 검색 단위 3,930개) 의 product_type 값은 아래 여섯 가지뿐이다 (investment_type 은 비었거나 product_type 과 같다).
  //   주식형 → 오르는 꺾은선 · 채권형 → 방패 · 재간접 → 겹친 층 · 단기금융 → 동전 더미 · 파생형 → 맥박 선 · 퇴직연금 → 모래시계
  //   그 밖 · 빈 값 → 작은 동그라미
  // 그림은 24×24 선 그림 (선 색 · 굵기는 app.css 의 .ptype svg). 값은 path d 문자열 또는 ["circle", cx, cy, r].
  const TYPE_ICONS = {
    "주식형": ["M3 17l5-5 4 4 8-8", "M15 8h5v5"],
    "채권형": ["M12 3l7 3v6c0 4-3 7-7 9-4-2-7-5-7-9V6z"],
    "재간접": ["M12 3l9 4.5-9 4.5-9-4.5z", "M3 12l9 4.5 9-4.5", "M3 16.5l9 4.5 9-4.5"],
    "단기금융": ["M5 6c0 1.7 3.1 3 7 3s7-1.3 7-3-3.1-3-7-3-7 1.3-7 3z", "M5 6v4c0 1.7 3.1 3 7 3s7-1.3 7-3V6",
      "M5 10v4c0 1.7 3.1 3 7 3s7-1.3 7-3v-4", "M5 14v4c0 1.7 3.1 3 7 3s7-1.3 7-3v-4"],
    "파생형": ["M3 12h4l3-7 4 14 3-7h4"],
    "퇴직연금": ["M6 3h12", "M6 21h12", "M7 3v2c0 3 5 5 5 7s-5 4-5 7v2", "M17 3v2c0 3-5 5-5 7s5 4 5 7v2"],
  };
  const TYPE_ICON_UNKNOWN = [["circle", 12, 12, 4]];

  function typeIcon(c) {
    const type = !blank(c.product_type) ? String(c.product_type) : (!blank(c.investment_type) ? String(c.investment_type) : "");
    const shapes = TYPE_ICONS[type] || TYPE_ICON_UNKNOWN;
    const svg = document.createElementNS(SVG, "svg");
    svg.setAttribute("viewBox", "0 0 24 24");
    svg.setAttribute("focusable", "false");
    for (const sh of shapes) {
      let el;
      if (Array.isArray(sh)) {
        el = document.createElementNS(SVG, "circle");
        el.setAttribute("cx", sh[1]); el.setAttribute("cy", sh[2]); el.setAttribute("r", sh[3]);
      } else {
        el = document.createElementNS(SVG, "path");
        el.setAttribute("d", sh);
      }
      svg.append(el);
    }
    return h("span", { class: "ptype", "aria-hidden": "true", title: type || "유형 정보 없음", "data-type": type || "unknown" }, svg);
  }

  // 가입 구분 · 상품 유형 꼬리표 (카드 이름 밑)
  function tagList(c) {
    const tags = [];
    if (!blank(c.account)) tags.push(h("span", { class: "tag acc", text: c.account }));
    if (!blank(c.product_type)) tags.push(h("span", { class: "tag", text: c.product_type }));
    // investment_type 은 비어 있거나 product_type 과 같다. 다를 때만 따로 보여 준다
    if (!blank(c.investment_type) && c.investment_type !== c.product_type) tags.push(h("span", { class: "tag", text: c.investment_type }));
    return h("div", { class: "tags" }, tags);
  }

  // "자세히" 단추: 누르면 target 을 펼치고 접는다.
  // opts (챗봇 카드의 "상품 정보" 단추가 씀): cls = 단추에 더 붙일 class, openLabel = 펼쳤을 때 이름 (기본 "접기")
  function toggleButton(target, label, opts) {
    const o = opts || {};
    const closed = label || "자세히";
    const btn = h("button", { type: "button", class: "more-toggle" + (o.cls ? " " + o.cls : ""), "aria-expanded": "false" }, closed, chevron());
    btn.addEventListener("click", () => {
      const open = target.hidden;
      target.hidden = !open;
      btn.setAttribute("aria-expanded", String(open));
      btn.firstChild.textContent = open ? (o.openLabel || "접기") : closed;
    });
    return btn;
  }

  // 상품 정보 줄 (2026-12-07 demo.js 에서 옮김. 데모 모드 카드의 "자세히" 와 챗봇 카드의 "상품 정보" 가 같이 쓴다):
  // 원금보장 · 만기 · 세제혜택 · 납입 방식 · 중도해지 (이름-값 줄) + 투자전략 전문 (.row.long, 높이 제한 · 안에서 스크롤) + 클래스 목록.
  // 칸 이름은 서버 rag_bridge.product_info 와 같다. 반환: dl 안에 넣을 줄 (div.row) 의 배열
  const PRODUCT_INFO_KEYS = ["protected_type", "maturity_type", "tax_type", "payment_type", "liquidity_conditions", "strategy", "class_list"];

  function productInfoRows(c) {
    const val = (v) => (blank(v) ? "정보 없음" : String(v));
    const rows = [
      ["원금보장", c.protected_type], ["만기", c.maturity_type], ["세제혜택", c.tax_type],
      ["납입 방식", c.payment_type], ["중도해지", c.liquidity_conditions],
    ].map(([k, v]) => h("div", { class: "row" }, h("dt", { text: k }), h("dd", { text: val(v) })));
    rows.push(h("div", { class: "row long" }, h("dt", { text: "투자전략" }), h("dd", { text: val(c.strategy) })));
    rows.push(h("div", { class: "row long" }, h("dt", { text: "클래스 목록" }),
      h("dd", { text: c.class_list && c.class_list.length ? c.class_list.join(", ") : "정보 없음" })));
    return rows;
  }

  // 카드에 상품 정보 칸이 하나라도 왔는지 (이 칸을 넣기 전에 저장된 대화의 카드에는 없다. 그때는 "정보 없음" 줄을 늘어놓지 않는다)
  const hasProductInfo = (c) => !!c && PRODUCT_INFO_KEYS.some((k) => c[k] !== undefined);

  // 위험 안내 목록 (※ 줄). 비었으면 고정 문장
  function noticeList(risk) {
    return h("ul", null, (risk && risk.length ? risk : [FALLBACK_NOTICE]).map((t) => h("li", { text: t })));
  }

  window.FM = {
    MAX_CHARS, FALLBACK_NOTICE, h, tidy, blank, autosize, getJSON, httpError, store, handoff,
    riskMeter, chevron, typeIcon, tagList, toggleButton, productInfoRows, hasProductInfo, noticeList,
  };
})();
