/* finmatch 데모 모드 (/). 빌드 없이 그대로 쓰는 스크립트. 공통 도우미는 common.js (전역 FM). 2026-12-05 팀 RAG 파이프라인으로 바꿈.
 *
 * 발표자 모드가 꺼져 있으면 (2026-12-07): 단추는 "대화 시작". 누르면 (⌘Enter · 예시 칩도) 그 질문을 첫 턴으로 챗봇 모드 (/chat) 로 넘어간다.
 *   질문은 주소가 아니라 sessionStorage (FM.handoff) 로 넘기고, chat.js 가 읽자마자 지운 뒤 새 대화로 보낸다.
 *   예시 칩은 질문 ID 를 같이 넘기므로 챗봇의 예시 단추와 같은 길로 답한다 (키가 있으면 실시간, 없을 때만 저장본).
 * 발표자 모드가 켜져 있으면 단추는 "찾기" 이고 아래 흐름 그대로다.
 *
 * 흐름: 찾기 (예시 칩은 누르면 바로 찾기) → /api/search (약 0.1초) 로 카드 10개를 받아 앞 3개를 "후보" 카드로 바로 그림 (이유 · 유의할 점 자리는 회색 막대)
 *       → 곧바로 /api/answer (보통 10초쯤. 키가 없을 때만 예시는 저장본이라 바로) 로 같은 검색 결과의 답변을 받아 채운다.
 *         결론 (headline) 은 카드 위, 이유는 카드의 "추천 이유", 확인할 점은 주황 "유의할 점" 줄, 발췌는 "자세히" 안,
 *         공통 주의점과 위험 안내는 카드 밑 블록 (위험 안내는 처음부터 늘 보인다).
 *       답변이 고르지 않은 카드는 흐려지며 빠지고, 남은 카드는 답변 순서로 다시 놓인다 ("추천 1, 2 …").
 *       추천 요청이 아니면 (조건 부족 · 관계없는 말) 카드 대신 안내 글. 키가 없으면 카드만 두고 짧은 안내.
 *       4~10위는 "더 보기" 로 펼치고, 답변에 쓰지 않은 상품이라 이유는 없다.
 * 새로 찾으면 앞 검색의 답변 요청은 끊는다 (AbortController). 화면에 상품 ID 는 오지 않는다 (카드는 검색 순위 slot 으로 맞춘다).
 * 상품 이름 · 질문 · 답변 글은 모두 textContent 로만 넣는다 (innerHTML 에 데이터를 넣지 않는다).
 */
(() => {
  "use strict";

  const PRESENTER_KEY = "finmatch.presenter";
  const { MAX_CHARS, h, tidy, blank, getJSON, riskMeter, typeIcon } = window.FM;

  const $ = (sel) => document.querySelector(sel);
  const input = $("#q");
  const form = $("#search-form");
  const goBtn = $("#go");
  const chipsEl = $("#chips");
  const results = $("#results");
  const presenterSw = $("#presenter");
  const countEl = $("#count");

  // 지금 질문 칸이 어떤 test 질문에서 왔는지 (발표자 모드의 정답 표시용). 글을 고치면 지운다.
  let picked = null;          // { question_id, question }
  let examples = [];
  let session = null;         // 검색 한 번 = 세션 하나 (답변 표 ticket · 끊기 신호 · 화면 요소를 가진다)

  /* ---------- 질문 칸 ---------- */

  const autosize = () => window.FM.autosize(input);

  function fillQuestion(question, qid) {
    input.value = question;
    picked = qid ? { question_id: qid, question } : null;
    autosize();
    updateCount();
    markChip();
    markPicker();
    input.focus();
    input.setSelectionRange(0, 0);
    input.scrollTop = 0;
  }

  input.addEventListener("input", () => {
    autosize();
    updateCount();
    // 고른 test 질문을 손으로 고치면 다른 질문이 되므로 정답 표시를 하지 않는다
    if (picked && input.value.trim() !== picked.question.trim()) {
      picked = null;
      markChip();
      markPicker();
    }
  });

  input.addEventListener("keydown", (e) => {
    if (e.key === "Enter" && (e.metaKey || e.ctrlKey) && !e.isComposing) {
      e.preventDefault();
      runSearch();
    }
  });

  form.addEventListener("submit", (e) => {
    e.preventDefault();
    runSearch();
  });

  window.addEventListener("resize", autosize);

  /* ---------- 예시 칩 ---------- */

  function renderChips() {
    chipsEl.replaceChildren(...examples.map((ex) =>
      h("button", {
        type: "button", class: "chip", "data-qid": ex.question_id, text: ex.title,
        // 누르면 질문 칸을 채우고 바로 찾는다 (질문 ID 를 붙여 보낸다. 키가 있으면 실시간, 없을 때만 저장본. 2026-12-07)
        onclick: () => { fillQuestion(ex.question, ex.question_id); runSearch(); },
      })));
    markChip();
  }

  function markChip() {
    for (const c of chipsEl.querySelectorAll(".chip")) {
      c.classList.toggle("on", !!picked && c.dataset.qid === picked.question_id);
    }
  }

  /* ---------- 발표자 모드 ---------- */

  let testList = null;        // [{question_id, preview}]
  const pickerList = $("#picker-list");
  const pickerFilter = $("#picker-filter");
  const pickerCount = $("#picker-count");
  const PICKER_MAX = 80;

  function readPresenter() {
    return window.FM.store.get(PRESENTER_KEY) === "1";
  }

  const presenterOn = () => document.body.classList.contains("presenter");
  // 보내기 단추 이름: 발표자 모드면 그 자리에서 찾고, 아니면 챗봇 대화로 넘어간다
  const goLabel = () => (presenterOn() ? "찾기" : "대화 시작");

  function setPresenter(on) {
    document.body.classList.toggle("presenter", on);
    presenterSw.checked = on;
    window.FM.store.set(PRESENTER_KEY, on ? "1" : "0");
    if (!goBtn.disabled) goBtn.textContent = goLabel();
    if (on) loadTestList();
  }

  presenterSw.addEventListener("change", () => setPresenter(presenterSw.checked));

  async function loadTestList() {
    if (testList) return;
    try {
      testList = await getJSON("/api/test-questions");
      renderPicker();
    } catch {
      pickerList.replaceChildren(h("li", { class: "none", text: "질문 목록을 불러오지 못했어요" }));
    }
  }

  function renderPicker() {
    if (!testList) return;
    const f = pickerFilter.value.trim().toLowerCase();
    const hits = f ? testList.filter((t) => t.question_id.toLowerCase().includes(f) || t.preview.toLowerCase().includes(f)) : testList;
    pickerCount.textContent = f ? `${hits.length}개 찾음 · 전체 ${testList.length}개` : `전체 ${testList.length}개`;
    const shown = hits.slice(0, PICKER_MAX);
    const items = shown.map((t) => h("li", {
      role: "option", "data-qid": t.question_id, onclick: () => pickTest(t.question_id),
    }, h("span", { class: "id", text: t.question_id }), h("span", { class: "pv", text: t.preview + "…" })));
    if (!items.length) items.push(h("li", { class: "none", text: "맞는 질문이 없어요" }));
    else if (hits.length > PICKER_MAX) items.push(h("li", { class: "none", text: `앞의 ${PICKER_MAX}개만 보여요. 더 좁혀 찾아 보세요` }));
    pickerList.replaceChildren(...items);
    markPicker();
  }

  function markPicker() {
    for (const li of pickerList.querySelectorAll("li[data-qid]")) {
      li.classList.toggle("on", !!picked && li.dataset.qid === picked.question_id);
    }
  }

  pickerFilter.addEventListener("input", renderPicker);

  async function pickTest(qid) {
    try {
      const q = await getJSON("/api/test-questions/" + encodeURIComponent(qid));
      fillQuestion(q.question, q.question_id);
    } catch {
      pickerCount.textContent = "질문을 불러오지 못했어요";
    }
  }


  /* ---------- 글자 수 ---------- */

  // 손으로 쓴 질문만 센다. 고른 예시 · test 질문을 고치지 않았으면 길이 한도가 없어서 숨긴다.
  function isPicked() {
    return !!picked && input.value.trim() === picked.question.trim();
  }

  function updateCount() {
    const n = input.value.trim().length;
    if (isPicked() || n === 0) {
      countEl.textContent = "";
      countEl.classList.remove("over");
      return;
    }
    countEl.textContent = `${n.toLocaleString()} / ${MAX_CHARS}자`;
    countEl.classList.toggle("over", n > MAX_CHARS);
  }

  /* ---------- 검색 ---------- */

  function newSession(question, qid) {
    if (session) {
      session.dead = true;
      session.ctrl.abort();     // 앞 검색의 답변 요청을 끊는다 (서버의 답변 생성은 끝까지 가지만 화면은 받지 않는다)
      clearInterval(session.timer);
    }
    session = { question, qid, ctrl: new AbortController(), dead: false, timer: null, view: null };
    return session;
  }

  function setBusy(on) {
    goBtn.disabled = on;
    goBtn.textContent = on ? "찾는 중…" : goLabel();
  }

  async function runSearch() {
    const question = input.value.trim();
    if (!question) { input.focus(); return; }
    const qid = isPicked() ? picked.question_id : null;
    if (!qid && question.length > MAX_CHARS) {
      updateCount();
      showError(`질문은 ${MAX_CHARS}자까지 쓸 수 있어요`, `지금 ${question.length.toLocaleString()}자예요. 조금 줄여서 다시 찾아 주세요.`, null);
      input.focus();
      return;
    }
    // 발표자 모드가 아니면 이 질문을 첫 턴으로 챗봇 화면에서 새 대화를 연다 (넘기지 못하면 이 화면에서 찾는다)
    if (!presenterOn() && window.FM.handoff.put(question, qid)) {
      window.location.assign("/chat");
      return;
    }
    const s = newSession(question, qid);

    setBusy(true);
    showSkeleton();
    let data;
    try {
      data = await getJSON("/api/search", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ question, question_id: qid }),
        signal: s.ctrl.signal,
      });
    } catch (e) {
      if (s !== session) return;     // 더 새로운 검색이 이미 시작됨
      setBusy(false);
      if (e && e.status === 413) showError("질문이 너무 길어요", e.detail || `질문은 ${MAX_CHARS}자까지 쓸 수 있어요.`, null);
      else showError("상품을 찾지 못했어요", "서버가 켜져 있는지 확인한 뒤 다시 시도해 주세요.", runSearch);
      return;
    }
    if (s !== session) return;
    setBusy(false);
    renderResults(s, data);
    fetchAnswer(s);
  }

  function showSkeleton() {
    const sk = () => h("div", { class: "skel" },
      h("span", { class: "shim t" }), h("span", { class: "shim n" }), h("span", { class: "shim g" }),
      h("span", { class: "shim" }), h("span", { class: "shim s2" }));
    results.replaceChildren(
      h("div", { class: "sub" }, h("h2", { text: "상품을 찾고 있어요" })),
      h("div", { class: "cards" }, sk(), sk(), sk()));
  }

  function showError(title, sub, retry) {
    results.replaceChildren(h("div", { class: "error-box" },
      h("p", { class: "t", text: title }),
      h("p", { class: "s", text: sub }),
      retry ? h("button", { type: "button", text: "다시 시도", onclick: retry }) : null));
  }

  /* ---------- 결과 그리기 ---------- */

  // 검색 결과 (카드) 를 먼저 그린다. 앞 n_answer 개 (보통 3개) 는 답변을 기다리는 카드, 나머지는 "더 보기".
  function renderResults(s, data) {
    const cards = data.cards || [];
    if (!cards.length) {
      showError("맞는 상품을 찾지 못했어요", "질문을 조금 더 자세히 적어 보세요.", null);
      return;
    }
    const nAnswer = Math.min(data.n_answer || 3, cards.length);
    const first = cards.slice(0, nAnswer);
    const rest = cards.slice(nAnswer);

    const headRight = h("div", { class: "sub-r" },
      h("span", { class: "meta presenter-only", text: `검색 ${data.search_seconds.toFixed(2)}초 · 상품 ${data.n_units.toLocaleString()}개에서 고름` }));
    const title = h("h2", { text: "이런 상품을 찾았어요" });
    const headline = h("div", { class: "headline", "aria-busy": "true" });
    const grid = h("div", { class: "cards" });
    const answerCards = first.map((c) => makeCard(c, true));
    grid.append(...answerCards.map((c) => c.el));
    const notices = h("div", { class: "notices" });

    const nodes = [
      h("div", { class: "sub" }, title, headRight),
      h("p", { class: "risk-note", text: "위험도 막대는 칠한 칸이 많을수록 위험해요 (1등급이 가장 높음)" }),
      presenterPanel(data, cards, nAnswer),
      headline,
      grid,
    ];
    let moreBtn = null, moreGrid = null;
    if (rest.length) {
      moreGrid = h("div", { class: "cards more-cards", hidden: true });
      moreGrid.append(...rest.map((c) => makeCard(c, false).el));
      moreBtn = h("button", {
        type: "button", class: "more-btn", text: `더 보기 (${rest.length}개)`,
        onclick: () => { moreGrid.hidden = false; moreBtn.remove(); },
      });
      headRight.append(moreBtn);
      nodes.push(moreGrid);
    }
    nodes.push(notices);
    results.replaceChildren(...nodes.filter(Boolean));

    s.ticket = data.ticket;
    s.view = { title, headline, grid, notices, answerCards, moreBtn, moreGrid, srcEl: null };
    setNotices(s, [], data.risk_notice || []);
    waitHeadline(s);
  }

  // 발표자 모드에서만 보이는 정답 요약 (상품 ID 는 서버가 보내지 않는다. 순위와 이름만)
  function presenterPanel(data, cards, nAnswer) {
    const p = data.presenter;
    if (!p) {
      return h("div", { class: "ppanel presenter-only" },
        h("div", { class: "ph" }, "정답 정보 없음", h("span", { class: "tagp", text: "발표자" })),
        h("div", { class: "ranks", text: "test 질문을 고르고 글을 고치지 않았을 때만 정답 순위를 보여 줘요." }));
    }
    const ranks = [...p.gold_slots, ...p.missed.map((m) => m.rank).filter((r) => r !== null && r !== undefined)]
      .sort((a, b) => a - b);
    const panel = h("div", { class: "ppanel presenter-only" },
      h("div", { class: "ph" },
        `정답 상품 ${p.n_gold}개 · 답변에 넣은 위 ${nAnswer}개 안에 ${p.n_hit_answer}개 · 위 ${cards.length}개 안 순위 ${p.gold_slots.length ? p.gold_slots.join(", ") + "위" : "없음"}`,
        h("span", { class: "tagp", text: p.question_id })),
      ranks.length ? h("div", { class: "ranks", text: "정답 순위 (같은 조건 상품을 묶은 순위): " + ranks.map((r) => r.toLocaleString() + "위").join(", ") }) : null);
    if (p.missed.length) {
      panel.append(h("ul", null, p.missed.map((m) => h("li", null,
        h("span", { class: "rk", text: m.rank ? m.rank.toLocaleString() + "위" : `후보 ${p.n_groups}개 밖` }),
        h("span", { text: m.fund_name || "(상품 목록에 없음)" })))));
    }
    return panel;
  }

  // 자세히: 상품 속성 + 투자전략 + 클래스. 답변이 오면 맨 위에 "상품 설명 발췌" 줄이 붙는다 (setExcerpt).
  function detailList(c) {
    const val = (v) => (blank(v) ? "정보 없음" : String(v));
    const rows = [
      ["원금보장", c.protected_type], ["만기", c.maturity_type], ["세제혜택", c.tax_type],
      ["납입 방식", c.payment_type], ["중도해지", c.liquidity_conditions],
    ].map(([k, v]) => h("div", { class: "row" }, h("dt", { text: k }), h("dd", { text: val(v) })));
    rows.push(h("div", { class: "row long" }, h("dt", { text: "투자전략" }), h("dd", { text: val(c.strategy) })));
    rows.push(h("div", { class: "row long" }, h("dt", { text: "클래스 목록" }),
      h("dd", { text: c.class_list && c.class_list.length ? c.class_list.join(", ") : "정보 없음" })));
    return h("dl", { class: "detail", hidden: true }, rows);
  }

  // 카드 하나. forAnswer = true 면 답변을 기다리는 카드 (이유 · 유의할 점 자리), false 면 "더 보기" 카드 (이유 없음).
  function makeCard(c, forAnswer) {
    const detail = detailList(c);
    const toggle = window.FM.toggleButton(detail);

    const rankEl = h("span", { class: "rank", text: forAnswer ? `후보 ${c.slot}` : `다른 후보 ${c.slot}` });
    const pm = [];
    if (typeof c.ltr_score === "number") pm.push(`재순위 점수 ${c.ltr_score.toFixed(4)}`);
    if (c.stage1_rank) pm.push(`1단계 ${c.stage1_rank}위`);
    const el = h("article", { class: "card" + (c.is_gold ? " gold" : "") + (forAnswer ? " waiting" : "") },
      h("div", { class: "card-top" },
        rankEl,
        c.is_gold ? h("span", { class: "badge presenter-only", text: "✓ 정답" }) : null,
        typeIcon(c)),
      h("h3", { class: "name", text: c.fund_name }),
      window.FM.tagList(c),
      riskMeter(c.risk_grade),
      pm.length ? h("div", { class: "pmeta presenter-only", text: `검색 ${c.slot}위 · ` + pm.join(" · ") }) : null);

    const card = { el, slot: c.slot, rankEl, detail, why: null, cau: null };
    if (forAnswer) {
      card.why = h("div", { class: "why" });
      card.cau = h("div", { class: "caution", hidden: true, "data-state": "idle" });   // 유의할 점 (이유 밑 한 줄)
      el.append(card.why, card.cau);
      setWhy(card, "waiting");
      setCaution(card, "loading");
    }
    el.append(toggle, detail);
    return card;
  }

  /* ---------- 답변을 기다리는 동안 ---------- */

  function waitHeadline(s) {
    const v = s.view;
    const sec = h("span", { class: "sec", text: "" });
    v.headline.setAttribute("aria-busy", "true");
    v.headline.replaceChildren(
      h("span", { class: "wait" }, "추천 이유와 확인할 점을 정리하고 있어요", sec),
      h("span", { class: "shim" }), h("span", { class: "shim s2" }));
    const t0 = Date.now();
    clearInterval(s.timer);
    s.timer = setInterval(() => {
      if (s.dead) { clearInterval(s.timer); return; }
      const n = Math.floor((Date.now() - t0) / 1000);
      if (n >= 2) sec.textContent = `${n}초`;      // 보통 10초쯤 걸린다
    }, 500);
  }

  // state: waiting (회색 막대) · done (이유 목록) · message (짧은 안내 글)
  function setWhy(card, state, payload) {
    const w = card.why;
    if (state === "waiting") {
      w.classList.add("queued");
      w.replaceChildren(h("span", { class: "wait", text: "이 상품이 맞는 이유를 살펴보고 있어요" }), h("span", { class: "shim" }), h("span", { class: "shim s2" }));
    } else if (state === "done") {
      w.classList.remove("queued");
      w.replaceChildren(h("ul", null, payload.map((t) => h("li", { text: tidy(t).trim() }))));
    } else if (state === "message") {
      w.classList.remove("queued");
      w.replaceChildren(h("span", { class: "wait", text: "추천 이유" }), h("span", { class: "msg", text: payload }));
    }
  }

  // state: loading (얇은 회색 막대) · done (글) · empty (줄을 숨김)
  function setCaution(card, state, text) {
    const c = card.cau;
    c.dataset.state = state;
    if (state === "loading") {
      c.hidden = false;
      c.setAttribute("aria-busy", "true");
      c.replaceChildren(h("span", { class: "cb" }, h("span", { class: "shim c" })));
      return;
    }
    c.removeAttribute("aria-busy");
    if (state !== "done" || !text) {
      c.hidden = true;
      c.replaceChildren();
      return;
    }
    c.hidden = false;
    c.replaceChildren(h("span", { class: "cb" }, h("span", { class: "cl", text: "유의할 점" }), document.createTextNode(tidy(text).trim())));
  }

  function setExcerpt(card, text) {
    if (blank(text)) return;
    card.detail.prepend(h("div", { class: "row long quote" }, h("dt", { text: "상품 설명 발췌" }), h("dd", { text: `“${text.trim()}”` })));
  }

  // 카드 밑 블록: 공통 주의점 (있을 때만) + 위험 안내 (늘 보임)
  function setNotices(s, common, risk) {
    const v = s.view;
    const kids = [];
    if (common && common.length) {
      kids.push(h("div", { class: "common" }, h("div", { class: "nh", text: "함께 확인할 점" }),
        h("ul", null, common.map((t) => h("li", { text: tidy(t).trim() })))));
    }
    kids.push(window.FM.noticeList(risk));
    v.notices.replaceChildren(...kids);
  }

  // 발표자 모드에서만 보이는 작은 글: 이 답변이 저장본인지 (cache, 키가 없을 때만) 방금 만든 것인지 (live, 키가 있으면 늘)
  function setSource(s, src) {
    const v = s.view;
    if (v.srcEl) { v.srcEl.remove(); v.srcEl = null; }
    if (src !== "cache" && src !== "live") return;
    v.srcEl = h("div", { class: "why-src presenter-only " + src, text: src === "cache" ? "답변: 저장본" : "답변: 실시간" });
    v.headline.after(v.srcEl);
  }

  /* ---------- 답변 받기 ---------- */

  async function fetchAnswer(s) {
    if (s.dead || !s.ticket || !s.view) return;
    const v = s.view;
    let a;
    try {
      a = await getJSON("/api/answer", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ ticket: s.ticket }),
        signal: s.ctrl.signal,
      });
    } catch (e) {
      if (s.dead || (e && e.name === "AbortError")) return;   // 새 검색으로 끊긴 것은 오류가 아니다
      a = { status: e && e.status === 404 ? "expired" : "error" };
    }
    if (s.dead || s !== session) return;
    clearInterval(s.timer);
    v.headline.removeAttribute("aria-busy");
    setSource(s, a.source);

    if (a.status === "ok") return applyAnswer(s, a);
    if (a.status === "routed") return applyRouted(s, a);

    // 답변 없이 카드만: 키 없음 · 오류 · 만료
    const msg = a.status === "no_key" ? (a.message || "답변 서비스가 아직 연결되지 않았어요.")
      : a.status === "expired" ? "검색 결과가 만료됐어요. 다시 찾아 주세요."
      : (a.message || "지금은 답변을 만들지 못했어요. 잠시 뒤 다시 시도해 주세요.");
    const retry = a.status === "error"
      ? h("button", { type: "button", class: "linkbtn", text: "다시 시도", onclick: () => { waitHeadline(s); v.answerCards.forEach((c) => { setWhy(c, "waiting"); setCaution(c, "loading"); }); fetchAnswer(s); } })
      : null;
    v.headline.replaceChildren(...[h("span", { class: "msg" + (a.status === "no_key" ? "" : " err"), text: msg }), retry].filter(Boolean));
    for (const c of v.answerCards) {
      setWhy(c, "message", a.status === "no_key" ? "답변 서비스가 연결되면 여기에 보여 드려요." : "추천 이유를 불러오지 못했어요.");
      setCaution(c, "empty");
    }
    setNotices(s, [], a.risk_notice);
  }

  function applyAnswer(s, a) {
    const v = s.view;
    v.headline.replaceChildren(document.createTextNode(tidy(a.headline || "").trim()));
    if (!a.headline || !a.headline.trim()) v.headline.hidden = true;

    const bySlot = new Map(v.answerCards.map((c) => [c.slot, c]));
    const kept = [];
    (a.items || []).forEach((it, i) => {
      const c = bySlot.get(it.slot);
      if (!c) return;
      kept.push(c);
      c.el.classList.remove("waiting");
      c.rankEl.textContent = `추천 ${i + 1}`;
      setWhy(c, "done", it.reasons || []);
      setCaution(c, it.caution ? "done" : "empty", it.caution);
      setExcerpt(c, it.excerpt);
    });
    // 모델이 고른 순서대로 카드를 다시 놓는다
    for (const c of kept) v.grid.append(c.el);

    // 답변에서 빠진 카드는 흐려지며 사라진다
    const dropped = v.answerCards.filter((c) => !kept.includes(c));
    for (const c of dropped) {
      c.el.classList.add("leaving");
      setTimeout(() => c.el.remove(), 320);
    }
    if (dropped.length && kept.length) {
      v.grid.after(h("p", { class: "dropped-note", text: `찾은 상품 중 ${dropped.length}개는 말씀하신 조건과 맞지 않아 뺐어요.` }));
    }
    if (!kept.length) {
      v.title.textContent = "조건에 꼭 맞는 상품을 찾지 못했어요";
      setTimeout(() => { v.grid.hidden = true; }, 330);
    }
    // "더 보기" 카드는 답변에 쓰지 않은 상품이라 이유 없이 그대로 둔다
    setNotices(s, a.common_cautions, a.risk_notice);
  }

  // 추천 요청이 아님 (조건 부족 · 관계없는 말): 카드 대신 안내 글
  function applyRouted(s, a) {
    const v = s.view;
    v.title.textContent = "조금 더 알려 주세요";
    v.headline.hidden = true;
    v.grid.replaceWith(h("div", { class: "guide", text: tidy(a.message || "").trim() }));
    if (v.moreBtn) v.moreBtn.remove();
    if (v.moreGrid) v.moreGrid.remove();
    const note = results.querySelector(".risk-note");
    if (note) note.remove();
    setNotices(s, [], a.risk_notice);
  }

  /* ---------- 시작 ---------- */

  async function init() {
    setPresenter(readPresenter());
    autosize();
    updateCount();
    try {
      examples = await getJSON("/api/examples");
      renderChips();
    } catch {
      chipsEl.replaceChildren(h("span", { class: "hint", text: "예시를 불러오지 못했어요. 서버가 켜져 있는지 확인해 주세요." }));
    }
  }

  init();
})();
