/* finmatch 챗봇 모드 (/chat). 빌드 없이 그대로 쓰는 스크립트. 공통 도우미는 common.js (전역 FM).
 *
 * 대화는 서버가 파일로 들고 있다 (web/conversations/<대화 ID>.json). 브라우저는 대화 ID 만 localStorage 에 둔다.
 *   다시 열면 GET /api/chat/<ID> 로 지난 턴을 받아 그린다. "새 대화" 는 ID 를 잊고 첫 화면으로 간다 (지난 대화 목록은 없음).
 * 턴 하나: POST /api/chat → NDJSON 한 줄씩 (start → stage … → done | error).
 *   기다리는 동안 말풍선 글이 서버가 알려 주는 실제 단계를 따라간다 (분류 → 검색 → 답변) + 걸린 초.
 *   상품을 추천하면 결론 한 문장 + 작은 카드 + 위험 안내, 추천 요청이 아니면 (조건 부족 · 관계없는 말) 글 말풍선.
 * 첫 화면의 예시 질문은 누르면 바로 보낸다 (질문 ID 를 붙여 보내므로 분류 없이 바로 답한다. 키가 있으면 실시간, 키가 없을 때만 데모 모드와 같은 저장본). 입력칸은 건드리지 않는다.
 *   첫 화면이 지나면 입력칸 바로 위의 작은 예시 줄 (#exbar) 이 늘 보인다 (2026-12-07). 대화 도중 누르면 새 대화로 시작해 그 예시를 첫 턴으로 보낸다.
 *   답을 기다리는 동안에는 예시를 누를 수 없다 (setBusy).
 * 데모 모드에서 넘어온 질문 (FM.handoff, sessionStorage) 은 읽자마자 지우고, 새 대화의 첫 턴으로 예시와 같은 길 (startFresh) 로 보낸다.
 * 상품 이름 · 질문 · 답변 글은 모두 textContent 로만 넣는다.
 */
(() => {
  "use strict";

  const { MAX_CHARS, h, tidy, blank, getJSON, httpError, store, riskMeter, typeIcon, tagList, toggleButton, productInfoRows, hasProductInfo, noticeList } = window.FM;
  const CID_KEY = "finmatch.chat.conversation";
  const STAGE_TEXT = {
    route: "질문을 이해하고 있어요",
    retrieve: "상품을 찾고 있어요",
    generate: "추천 이유를 정리하고 있어요",
  };
  const MSG_LOST = "연결이 끊겨 답을 받지 못했어요. 잠시 뒤 다시 시도해 주세요.";

  const $ = (sel) => document.querySelector(sel);
  const thread = $("#thread");
  const form = $("#composer");
  const input = $("#q");
  const sendBtn = $("#send");
  const countEl = $("#count");
  const errEl = $("#composer-err");
  const newBtn = $("#new-chat");
  const exbar = $("#exbar");
  const exChips = $("#exbar-chips");

  let cid = store.get(CID_KEY);
  let examples = [];
  let busy = false;
  let savedTurns = 0;     // 지금 대화에서 서버에 저장된 턴 수 (키 없음 · 오류 턴은 저장되지 않는다)

  /* ---------- 입력칸 ---------- */

  const autosize = () => window.FM.autosize(input);

  function updateCount() {
    const n = input.value.trim().length;
    countEl.textContent = n ? `${n.toLocaleString()} / ${MAX_CHARS}자` : "";
    countEl.classList.toggle("over", n > MAX_CHARS);
    if (n <= MAX_CHARS) showComposerError(null);
  }

  function showComposerError(msg) {
    errEl.hidden = !msg;
    errEl.textContent = msg || "";
  }

  function clearInput() {
    input.value = "";
    autosize();
    updateCount();
  }

  input.addEventListener("input", () => { autosize(); updateCount(); });
  input.addEventListener("keydown", (e) => {
    // Enter = 보내기, Shift+Enter = 줄바꿈. 한글 조합 중 Enter (isComposing) 는 글자 확정이라 보내지 않는다
    if (e.key === "Enter" && !e.shiftKey && !e.isComposing && e.keyCode !== 229) {
      e.preventDefault();
      sendFromInput();
    }
  });
  form.addEventListener("submit", (e) => { e.preventDefault(); sendFromInput(); });
  window.addEventListener("resize", autosize);

  function sendFromInput() {
    if (busy) return;
    const text = input.value.trim();
    if (!text) { input.focus(); return; }
    if (text.length > MAX_CHARS) {
      updateCount();
      showComposerError(`질문은 ${MAX_CHARS}자까지 쓸 수 있어요. 지금 ${text.length.toLocaleString()}자예요.`);
      input.focus();
      return;
    }
    clearInput();
    sendTurn(text, null);
  }

  function setBusy(on) {
    busy = on;
    sendBtn.disabled = on;
    newBtn.disabled = on;
    for (const b of document.querySelectorAll(".exq button, #exbar button")) b.disabled = on;
  }

  /* ---------- 말풍선 ---------- */

  function scrollToEnd() {
    window.scrollTo({ top: document.documentElement.scrollHeight });
  }

  function addBubble(el) {
    thread.append(el);
    scrollToEnd();
    return el;
  }

  const userBubble = (text) => h("div", { class: "msg user", text });
  const textBubble = (text, extra) => h("div", { class: "msg bot" + (extra ? " " + extra : ""), text: tidy(text).trim() });

  // 기다리는 말풍선. setStage 로 글을 바꾸고, 2초부터 걸린 초를 붙인다
  function progressBubble(first) {
    const label = h("span", { class: "stage", text: first });
    const sec = h("span", { class: "sec" });
    const el = h("div", { class: "msg bot progress", role: "status", "aria-live": "polite" },
      h("span", { class: "dots", "aria-hidden": "true" }, h("i"), h("i"), h("i")), label, sec);
    const t0 = Date.now();
    const timer = setInterval(() => {
      const n = Math.floor((Date.now() - t0) / 1000);
      if (n >= 2) sec.textContent = `${n}초`;
    }, 500);
    return {
      el,
      setStage(name) {
        if (!STAGE_TEXT[name]) return;
        label.textContent = STAGE_TEXT[name];
        el.dataset.trail = (el.dataset.trail ? el.dataset.trail + " " : "") + name;   // 지나온 단계 (시험이 순서를 본다)
      },
      done() { clearInterval(timer); },
    };
  }

  // 상품 답의 작은 카드: 이름 · 꼬리표 · 위험도 막대 · 이유 한 줄. 자세히: 이유 전부 · 상품 설명 발췌 · 유의할 점
  //   + 맨 아래 "상품 정보" 토글 (2026-12-07): 처음엔 접혀 있고, 펼치면 데모 모드 카드의 자세히와 같은 줄 (FM.productInfoRows).
  //   서버가 상품 정보 칸을 보낸 카드만 (이 칸을 넣기 전에 저장된 대화의 카드에는 토글을 달지 않는다).
  //   자세히 칸 = div.cdetail 하나 (이유 등 dl.detail · 상품 정보 단추 · 상품 정보 dl.detail.pinfo 를 나란히). 단추를 dl 안에 넣지 않는다.
  function compactCard(it, n) {
    const c = it.card || {};
    const reasons = (it.reasons || []).filter((t) => !blank(t));
    const rows = [];
    if (reasons.length) {
      rows.push(h("div", { class: "row long" }, h("dt", { text: "추천 이유" }),
        h("dd", null, h("ul", null, reasons.map((t) => h("li", { text: tidy(t).trim() }))))));
    }
    if (!blank(it.excerpt)) {
      rows.push(h("div", { class: "row long quote" }, h("dt", { text: "상품 설명 발췌" }), h("dd", { text: `“${it.excerpt.trim()}”` })));
    }
    if (!blank(it.caution)) {
      rows.push(h("div", { class: "row long caution-row" }, h("dt", { text: "유의할 점" }), h("dd", { text: tidy(it.caution).trim() })));
    }
    let info = null;
    if (hasProductInfo(c)) {
      const list = h("dl", { class: "detail pinfo", hidden: true }, productInfoRows(c));
      info = [toggleButton(list, "상품 정보", { cls: "pinfo-toggle", openLabel: "상품 정보 접기" }), list];
    }
    const has = rows.length || info;
    const detail = has ? h("div", { class: "cdetail", hidden: true },
      rows.length ? h("dl", { class: "detail" }, rows) : null, info) : null;
    return h("article", { class: "ccard" },
      h("div", { class: "card-top" }, h("span", { class: "rank", text: `추천 ${n}` }), typeIcon(c)),
      h("h3", { class: "name", text: c.fund_name || "" }),
      tagList(c),
      riskMeter(c.risk_grade),
      reasons.length ? h("p", { class: "reason1", text: tidy(reasons[0]).trim() }) : null,
      has ? toggleButton(detail) : null,
      detail);
  }

  // 서버가 준 답 하나 → 말풍선
  function answerBubble(a, retryText) {
    a = a || {};
    if (a.status === "ok" && a.items && a.items.length) {
      const notes = h("div", { class: "ans-notes" });
      if (a.common_cautions && a.common_cautions.length) {
        notes.append(h("div", { class: "common" }, h("ul", null, a.common_cautions.map((t) => h("li", { text: tidy(t).trim() })))));
      }
      notes.append(noticeList(a.risk_notice));
      return h("div", { class: "msg bot wide answer" },
        blank(a.headline) ? null : h("p", { class: "ans-head", text: tidy(a.headline).trim() }),
        h("div", { class: "ccards" }, a.items.map((it, i) => compactCard(it, i + 1))),
        notes);
    }
    if (a.status === "ok") {
      return textBubble(blank(a.headline) ? "찾아본 상품 중에는 말씀하신 조건에 맞는 상품이 없었어요." : a.headline, "plain");
    }
    if (a.status === "routed") return textBubble(a.message || "", "plain routed");
    // 키 없음: 회색 안내 글 (데모 모드의 같은 안내처럼). 오류가 아니다
    if (a.status === "no_key") return textBubble(a.message || "", "plain nokey");
    // refused · error: 빨간 글. 오류면 같은 질문을 다시 보내는 단추
    const el = textBubble(a.message || MSG_LOST, "err");
    if (a.status === "error" && retryText) {
      el.append(h("button", {
        type: "button", class: "linkbtn", text: "다시 시도",
        onclick: (e) => { if (busy) return; e.currentTarget.remove(); sendTurn(retryText, null, true); },
      }));
    }
    return el;
  }

  /* ---------- 첫 화면 ---------- */

  function renderWelcome() {
    const buttons = examples.map((ex) => h("button", {
      type: "button", "data-qid": ex.question_id, title: ex.question,
      onclick: () => startFresh(ex.question, ex.question_id),
    }, h("span", { class: "t", text: ex.title }), h("span", { class: "q", text: ex.question })));
    thread.replaceChildren(h("div", { class: "welcome" },
      h("p", { class: "hello", text: "안녕하세요! 어떤 상품을 찾고 계세요?" }),
      h("p", { class: "hello-s", text: "나이 · 투자 목적 · 감당할 수 있는 위험 정도처럼 원하는 조건을 편하게 적어 주세요. 이어서 물어보셔도 앞 대화를 기억해요." }),
      buttons.length ? h("span", { class: "ex-label", text: "예시 질문으로 시작해 보기" }) : null,
      buttons.length ? h("div", { class: "exq", role: "group", "aria-label": "예시 질문" }, buttons)
        : h("p", { class: "hint", text: "예시를 불러오지 못했어요. 서버가 켜져 있는지 확인해 주세요." })));
    syncExbar();
  }

  /* ---------- 입력칸 위 예시 줄 (첫 화면이 지나면 늘 보임) ---------- */

  function renderExbar() {
    exChips.replaceChildren(...examples.map((ex) => h("button", {
      type: "button", class: "chip", "data-qid": ex.question_id, title: ex.question, text: ex.title,
      onclick: () => startFresh(ex.question, ex.question_id),
    })));
    syncExbar();
  }

  // 첫 화면에는 큰 예시 단추가 있으니 숨기고, 대화가 시작되면 보인다
  function syncExbar() {
    exbar.hidden = !examples.length || !!thread.querySelector(".welcome");
  }

  function forgetConversation() {
    cid = null;
    savedTurns = 0;
    store.del(CID_KEY);
    showComposerError(null);
  }

  function newConversation() {
    if (busy) return;
    forgetConversation();
    clearInput();                 // 새 대화는 입력칸도 비우고 높이를 되돌린다
    renderWelcome();
    input.focus();
  }

  // 새 대화로 시작해 text 를 첫 턴으로 보낸다 (예시 단추 · 예시 줄 · 데모 모드에서 넘어온 질문이 모두 이 길).
  // 답을 기다리는 중이면 무시한다 (같은 대화 동시 턴 막기와 같이, 도는 턴의 대화 ID 를 건드리지 않는다)
  function startFresh(text, qid) {
    if (busy) return;
    forgetConversation();
    thread.replaceChildren();
    sendTurn(text, qid);
  }

  newBtn.addEventListener("click", newConversation);

  /* ---------- 턴 하나 보내기 ---------- */

  async function sendTurn(text, qid, isRetry) {
    if (busy) return;
    setBusy(true);
    showComposerError(null);
    const welcome = thread.querySelector(".welcome");
    if (welcome) welcome.remove();
    syncExbar();
    if (!isRetry) addBubble(userBubble(text));
    const prog = progressBubble("질문을 보내고 있어요");
    addBubble(prog.el);

    let final = null;
    try {
      const res = await fetch("/api/chat", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ conversation_id: cid, message: text, question_id: qid }),
      });
      if (!res.ok) {
        const err = await httpError(res);
        // 409 (앞 턴이 아직 도는 중 · 대화가 너무 김) · 413 (너무 긴 질문) 은 다시 보내도 같으므로 다시 시도 단추를 달지 않는다
        final = { status: res.status === 409 || res.status === 413 ? "refused" : "error", message: err.detail || MSG_LOST };
      } else {
        final = await readStream(res, prog);
      }
    } catch {
      final = { status: "error", message: MSG_LOST };
    }
    prog.done();
    prog.el.replaceWith(answerBubble(final || { status: "error", message: MSG_LOST }, text));
    scrollToEnd();
    setBusy(false);
    input.focus();
  }

  // NDJSON 을 한 줄씩 읽는다. 한글이 조각 경계에서 잘려도 되도록 stream 모드로 풀고, 줄이 끝날 때까지 모은다
  async function readStream(res, prog) {
    const reader = res.body.getReader();
    const dec = new TextDecoder("utf-8");
    let buf = "", final = null;
    const take = (line) => {
      if (!line.trim()) return;
      let ev;
      try { ev = JSON.parse(line); } catch { return; }
      if (ev.type === "start" && ev.conversation_id) {
        cid = ev.conversation_id;
        store.set(CID_KEY, cid);
      } else if (ev.type === "stage") {
        prog.setStage(ev.stage);
      } else if (ev.type === "done") {
        final = (ev.turn && ev.turn.answer) || null;
        if (ev.saved) savedTurns += 1;
        // 저장된 턴이 하나도 없는 대화의 턴이 저장되지 않고 끝나면 (키 없음 · 오류) 서버에 대화 파일이 없다.
        // 대화 ID 를 잊어서 새로 고침 때 404 없이 첫 화면이 되게 한다. 앞 턴이 저장된 대화면 그대로 둔다
        else if (savedTurns === 0) { cid = null; store.del(CID_KEY); }
      } else if (ev.type === "error") {
        final = { status: "error", message: ev.message || MSG_LOST };
      }
    };
    for (;;) {
      const { value, done } = await reader.read();
      if (done) break;
      buf += dec.decode(value, { stream: true });
      let i;
      while ((i = buf.indexOf("\n")) >= 0) {
        take(buf.slice(0, i));
        buf = buf.slice(i + 1);
      }
    }
    buf += dec.decode();
    take(buf);
    return final;
  }

  /* ---------- 다시 열었을 때 ---------- */

  function renderTurns(data) {
    savedTurns = (data.turns || []).length;
    const nodes = [];
    for (const t of data.turns || []) {
      nodes.push(userBubble(t.user || ""));
      nodes.push(answerBubble(t.answer));
    }
    thread.replaceChildren(...nodes);
    syncExbar();
  }

  // 다른 창에서 보낸 질문의 답을 서버가 아직 만들고 있으면, 끝날 때까지 기다렸다가 다시 그린다
  async function waitPending(data) {
    setBusy(true);
    thread.append(userBubble(data.pending));
    const prog = progressBubble("답을 만들고 있어요");
    addBubble(prog.el);
    for (;;) {
      await new Promise((r) => setTimeout(r, 1500));
      try {
        data = await getJSON("/api/chat/" + encodeURIComponent(cid));
      } catch { break; }
      if (!data.pending) break;
    }
    prog.done();
    if (data && data.turns) renderTurns(data);
    setBusy(false);
  }

  async function restore() {
    if (!cid) return false;
    let data;
    try {
      data = await getJSON("/api/chat/" + encodeURIComponent(cid));
    } catch (e) {
      if (e && (e.status === 404 || e.status === 400)) { cid = null; store.del(CID_KEY); }
      return false;
    }
    if (!(data.turns && data.turns.length) && !data.pending) return false;
    renderTurns(data);
    scrollToEnd();
    if (data.pending) waitPending(data);
    return true;
  }

  async function init() {
    // 데모 모드에서 넘어온 질문: 기다리기 전에 읽고 바로 지운다. 있으면 앞 대화를 잊고 새 대화로 시작한다
    const handed = window.FM.handoff.take();
    if (handed) forgetConversation();
    autosize();
    updateCount();
    try { examples = await getJSON("/api/examples"); } catch { examples = []; }
    renderExbar();
    if (handed) startFresh(handed.question, handed.question_id);
    else if (!(await restore())) renderWelcome();
    document.body.dataset.ready = "1";       // 시험이 첫 그림이 끝났는지 보는 표시
  }

  init();
})();
