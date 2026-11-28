// HSE final project deck, English and Korean (same content, same design).
// Run: NODE_PATH=slides/node_modules PPTX_SKILL=<pptx skill dir> node slides/build_deck.js
// Story follows the patient's timeline: problem → data → before onset (when?) → at onset (who?) → after onset (how?) → conclusion
//
// Design system
//   palette  : KU crimson (dark slides + accent), warm charcoal text, champagne gold on dark, warm-gray cards; soft cool-gray cards; teal/amber only for trust levels
//   type     : Pretendard (KO + EN), title 26–27 pt, body 12.5–15 pt, captions 11 pt
//   grid     : 13.33 × 7.5 in, 0.6 in margins, content band y 1.6–6.8, 0.25 in gutters
//   motifs   : numbered section kicker, 4-step progress tracker, dark section dividers, pale-red takeaway box
const path = require("path");
const fs = require("fs");
const pptxgen = require("pptxgenjs");
const React = require("react");
const ReactDOMServer = require("react-dom/server");
const sharp = require("sharp");
const fa = require("react-icons/fa");
const { applyTheme } = require(path.join(process.env.PPTX_SKILL, "scripts/apply_theme.js"));

const ROOT = path.resolve(__dirname, "..");
const FIG = (n) => path.join(ROOT, "output/figures", n);
const SIZES = JSON.parse(fs.readFileSync(path.join(__dirname, "figsizes.json"), "utf8"));
// KU crimson (approx.; swap for the official value from the KU UI manual if needed) + warm charcoal, champagne gold, warm gray
const H = { ink: "231F20", ink2: "57504F", muted: "948B8A", line: "E7E2E1", card: "F5F3F2", bg: "FFFFFF",
            red: "9E1B32", redSoft: "F8E9EB", dark: "7A1426", gold: "B8955A",
            teal: "2F7A5B", tealSoft: "E6F2EC", amber: "A8620F", amberSoft: "FBF0DE", blue: "2A78D6", blueSoft: "E6EFFB",
            navy2: "9A3446", onDark: "EBD3D7", accentOnDark: "E3C58E", dimOnDark: "C98E98" };
const COLORS = { dk1: H.ink, lt1: "FFFFFF", dk2: H.ink2, lt2: H.card, accent1: H.red, accent2: H.blue, accent3: H.teal, accent4: H.amber,
                 accent5: H.gold, accent6: "EB6834", hlink: H.blue, folHlink: "6250D6" };
const FONT = "Pretendard";

async function icon(Comp, color) {
  const svg = ReactDOMServer.renderToStaticMarkup(React.createElement(Comp, { color: "#" + color, size: 256 }));
  return "image/png;base64," + (await sharp(Buffer.from(svg)).png().toBuffer()).toString("base64");
}

async function build(lang) {
  const KO = lang === "ko";
  const t = (en, ko) => (KO ? ko : en);
  const CS = KO ? 0 : 2;
  const THEME = { name: "KU Crimson", headFontFace: FONT, bodyFontFace: FONT, colors: COLORS };
  const OUT = path.join(ROOT, `output/figures/slides/HSE_circulatory_failure_${lang}.pptx`);
  const pres = new pptxgen();
  pres.layout = "LAYOUT_WIDE";
  pres.title = t("Circulatory failure in the ICU: when, who and how", "중환자실 순환부전: 언제, 누구, 어떻게");
  pres.author = "HSE final project team";
  pres.theme = { headFontFace: FONT, bodyFontFace: FONT };
  const C = pres.SchemeColor;

  // ---------------------------------------------------------------- layouts
  pres.defineSlideMaster({ title: "COVER", background: { color: H.dark }, objects: [
    { placeholder: { options: { name: "kicker", type: "body", x: 0.8, y: 1.15, w: 11, h: 0.4, fontSize: 13, bold: true, color: H.accentOnDark, charSpacing: KO ? 1 : 3 }, text: "" } },
    { placeholder: { options: { name: "title", type: "title", x: 0.8, y: 1.65, w: 11.7, h: 1.9, fontSize: KO ? 44 : 38, bold: true, color: C.background1, fontFace: FONT, valign: "top", align: "left", lineSpacingMultiple: 1.12 }, text: "" } },
  ] });
  pres.defineSlideMaster({ title: "DIVIDER", background: { color: H.dark }, objects: [
    { placeholder: { options: { name: "kicker", type: "body", x: 0.8, y: 1.6, w: 3, h: 1.7, fontSize: 96, bold: true, color: H.accentOnDark, fontFace: FONT }, text: "" } },
    { placeholder: { options: { name: "title", type: "title", x: 0.8, y: 3.4, w: 11.5, h: 1.0, fontSize: 40, bold: true, color: C.background1, fontFace: FONT, valign: "top", align: "left" }, text: "" } },
    { placeholder: { options: { name: "body", type: "body", x: 0.8, y: 4.5, w: 10.5, h: 1.2, fontSize: 18, color: H.onDark, valign: "top", lineSpacingMultiple: 1.25 }, text: "" } },
  ] });
  pres.defineSlideMaster({ title: "CONTENT", background: { color: H.bg }, margin: [0.5, 0.6, 0.6, 0.6], objects: [
    { placeholder: { options: { name: "kicker", type: "body", x: 0.6, y: 0.36, w: 7.6, h: 0.3, fontSize: 11, bold: true, color: H.ink2, charSpacing: CS, margin: 0 }, text: "" } },
    { placeholder: { options: { name: "title", type: "title", x: 0.6, y: 0.72, w: 12.1, h: 0.7, fontSize: KO ? 26 : 27, bold: true, color: C.text1, fontFace: FONT, valign: "top", align: "left", margin: 0 }, text: "" } },
    { line: { x: 0.6, y: 6.98, w: 12.13, h: 0, line: { color: H.line, width: 0.75 } } },
    { text: { text: t("HSE Final Project  ·  Circulatory failure in the ICU", "HSE 기말 프로젝트  ·  중환자실 순환부전"), options: { x: 0.6, y: 7.05, w: 7, h: 0.28, fontSize: 9.5, color: H.muted, margin: 0 } } },
  ], slideNumber: { x: 12.23, y: 7.05, w: 0.5, h: 0.28, fontSize: 9.5, color: H.muted, align: "right" } });

  // ---------------------------------------------------------------- helpers
  const STAGES = [t("Data", "데이터"), t("When", "언제"), t("Who", "누구"), t("How", "어떻게")];
  const content = (section, num, label, title, stage) => {
    const s = pres.addSlide({ masterName: "CONTENT", sectionTitle: section });
    s.addText([{ text: num, options: { color: H.red } }, { text: "   " + label, options: { color: H.ink2 } }], { placeholder: "kicker" });
    s.addText(title, { placeholder: "title" });
    if (stage !== null && stage !== undefined) {
      const x0 = 8.6, w = 1.03;
      s.addShape(pres.shapes.ROUNDED_RECTANGLE, { x: x0 - 0.04, y: 0.29, w: w * 4 + 0.08, h: 0.38, rectRadius: 0.19, fill: { color: H.card }, line: { color: H.card } });
      STAGES.forEach((nm, i) => {
        const on = i === stage, done = i < stage;
        if (on) s.addShape(pres.shapes.ROUNDED_RECTANGLE, { x: x0 + i * w, y: 0.32, w: w - 0.02, h: 0.32, rectRadius: 0.16, fill: { color: H.ink }, line: { color: H.ink } });
        s.addText((done ? "✓ " : "") + nm, { isTextBox: true, x: x0 + i * w, y: 0.32, w: w - 0.02, h: 0.32, margin: 0, fontSize: 10, bold: on, align: "center", valign: "middle", color: on ? "FFFFFF" : (done ? H.ink2 : H.muted) });
      });
    }
    return s;
  };
  const divider = (section, num, stage, title, body) => {
    const s = pres.addSlide({ masterName: "DIVIDER", sectionTitle: section });
    s.addText(num, { placeholder: "kicker" });
    s.addText(title, { placeholder: "title" });
    s.addText(body, { placeholder: "body" });
    if (stage === null) return s;
    const xs = [0.8, 3.95, 7.1, 10.25];
    s.addShape(pres.shapes.LINE, { x: 0.8, y: 6.35, w: 11.7, h: 0, line: { color: H.navy2, width: 2 } });
    STAGES.forEach((nm, i) => {
      const on = stage === "all" || i === stage;
      s.addShape(pres.shapes.OVAL, { x: xs[i], y: 6.24, w: 0.22, h: 0.22, fill: { color: on ? H.accentOnDark : (i < stage ? H.dimOnDark : H.navy2) }, line: { color: on ? H.accentOnDark : H.navy2 } });
      s.addText(nm, { isTextBox: true, x: xs[i] - 0.2, y: 6.55, w: 2.4, h: 0.36, margin: 0, fontSize: 13, bold: on, color: on ? "FFFFFF" : H.dimOnDark, valign: "middle" });
    });
    return s;
  };
  const fit = (slide, name, x, y, w, h, opts = {}) => {
    const [pw, ph] = SIZES[name]; const r = Math.min(w / pw, h / ph); const iw = pw * r, ih = ph * r;
    const ix = opts.left ? x : x + (w - iw) / 2, iy = opts.top ? y : y + (h - ih) / 2;
    slide.addImage({ path: FIG(name), x: ix, y: iy, w: iw, h: ih, altText: name, objectName: name });
  };
  const text = (slide, tx, o) => slide.addText(tx, { isTextBox: true, margin: 0, fontSize: 14, color: H.ink, valign: "top", lineSpacingMultiple: 1.15, ...o });
  const caption = (slide, tx, x, y, w) => text(slide, tx, { x, y, w, h: 0.4, fontSize: 11, color: H.muted });
  const card = (slide, x, y, w, h, fill = H.card) => slide.addShape(pres.shapes.ROUNDED_RECTANGLE, { x, y, w, h, rectRadius: 0.1, fill: { color: fill }, line: { color: fill } });
  const outline = (slide, x, y, w, h) => slide.addShape(pres.shapes.ROUNDED_RECTANGLE, { x, y, w, h, rectRadius: 0.1, fill: { color: "FFFFFF" }, line: { color: H.line, width: 1 } });
  const takeaway = (slide, tx, x, y, w, h, label) => {
    card(slide, x, y, w, h, H.redSoft);
    text(slide, label || t("TAKEAWAY", "핵심"), { x: x + 0.25, y: y + 0.17, w: w - 0.5, h: 0.25, fontSize: 10, bold: true, color: H.red, charSpacing: CS });
    text(slide, tx, { x: x + 0.25, y: y + 0.47, w: w - 0.5, h: h - 0.58, fontSize: 14, bold: true, color: H.ink });
  };
  const stat = (slide, x, y, w, big, label, color = H.red, size = 34) => {
    text(slide, big, { x, y, w, h: size / 60 + 0.1, fontSize: size, bold: true, color });
    text(slide, label, { x, y: y + size / 60 + 0.18, w, h: 0.8, fontSize: 12.5, color: H.ink2 });
  };
  const bullets = (slide, items, o) => slide.addText(items.map((x, i) => ({ text: x, options: { bullet: { indent: 14 }, breakLine: i < items.length - 1 } })),
    { isTextBox: true, margin: 0, color: H.ink, paraSpaceAfter: 9, valign: "top", lineSpacingMultiple: 1.12, fontSize: 14, ...o });
  const heading = (slide, tx, x, y, w) => text(slide, tx, { x, y, w, h: 0.35, fontSize: 15, bold: true, color: H.ink });
  const circleIcon = async (slide, Comp, x, y, d = 0.56, fill = H.ink) => {
    slide.addShape(pres.shapes.OVAL, { x, y, w: d, h: d, fill: { color: fill }, line: { color: fill } });
    slide.addImage({ data: await icon(Comp, "FFFFFF"), x: x + d * 0.24, y: y + d * 0.24, w: d * 0.52, h: d * 0.52 });
  };
  const table = (slide, header, rows, opts, hiRow = -1) => {
    const hdr = header.map((x) => ({ text: x, options: { bold: true, color: H.ink2, fill: { color: H.card }, fontSize: 10.5 } }));
    slide.addTable([hdr, ...rows.map((r, i) => r.map((c, j) => ({ text: c, options: { bold: i === hiRow, color: i === hiRow && j === 0 ? H.red : H.ink, fill: { color: i === hiRow ? H.redSoft : "FFFFFF" } } })))],
      { fontSize: 12, color: H.ink, border: [{ type: "none" }, { type: "none" }, { type: "solid", pt: 0.75, color: H.line }, { type: "none" }], rowH: 0.4, margin: [0.04, 0.1, 0.04, 0.1], valign: "middle", ...opts });
  };

  // =========================================================== 0. Opening
  const SEC0 = t("0 · Problem", "0 · 문제 제기");
  pres.addSection({ title: SEC0 });
  let s = pres.addSlide({ masterName: "COVER", sectionTitle: SEC0 });
  s.addText(t("HSE FINAL PROJECT  ·  RESEARCH QUESTION", "HSE 기말 프로젝트  ·  연구 질문"), { placeholder: "kicker" });
  s.addText(t("Can ICU data predict, classify and\nhelp treat circulatory failure?", "중환자실 순환부전, 데이터로\n미리 알고, 나누고, 치료할 수 있을까?"), { placeholder: "title" });
  text(s, t("And how far can each answer be trusted?", "그리고 그 답은 얼마나 믿을 만한가?"), { x: 0.8, y: KO ? 3.6 : 3.35, w: 11, h: 0.45, fontSize: KO ? 22 : 20, bold: true, color: H.accentOnDark });
  // the three moments as a timeline: one short question each
  const cx = [0.8, 4.85, 8.9];
  s.addShape(pres.shapes.LINE, { x: 0.8, y: 4.6, w: 11.73, h: 0, line: { color: H.navy2, width: 2 } });
  [[t("BEFORE ONSET  ·  TASK 2", "발병 전  ·  TASK 2"), t("When will it come?", "언제 올까?")],
   [t("AT ONSET  ·  TASK 3", "발병 순간  ·  TASK 3"), t("What type is it?", "어떤 유형인가?")],
   [t("AFTER ONSET  ·  TASK 4", "발병 후  ·  TASK 4"), t("How should we treat it?", "어떻게 치료할까?")]].forEach(([lab, q], i) => {
    s.addShape(pres.shapes.OVAL, { x: cx[i], y: 4.48, w: 0.24, h: 0.24, fill: { color: H.accentOnDark }, line: { color: H.accentOnDark } });
    text(s, lab, { x: cx[i], y: 4.93, w: 3.8, h: 0.3, fontSize: 11, bold: true, color: H.accentOnDark, charSpacing: KO ? 0 : 2 });
    text(s, q, { x: cx[i], y: 5.3, w: 3.9, h: 0.55, fontSize: KO ? 24 : 22, bold: true, color: "FFFFFF" });
  });
  text(s, t("7,340 ICU stays  ·  4,000 patients  ·  December 2026", "중환자실 입실 7,340건  ·  환자 4,000명  ·  2026년 12월"), { x: 0.8, y: 6.6, w: 9, h: 0.3, fontSize: 12, color: H.onDark });
  s.addNotes("안녕하세요. 저희 발표는 환자의 시간 순서를 따라갑니다. 순환부전이 오기 전에 언제 올지, 오는 순간 어떤 유형인지, 온 뒤에 어떻게 치료할지를 데이터로 답하고, 각 답을 얼마나 믿을 수 있는지까지 따졌습니다.");

  s = content(SEC0, "00", t("PROBLEM", "문제"), t("One in three ICU stays develops circulatory failure, and mortality nearly triples", "ICU 환자 셋 중 한 명은 순환부전을 겪고, 이들의 사망률은 세 배 가까이 높다"), null);
  const p0 = [["34%", t("of 7,340 ICU stays develop it; about one third in the literature too (Vincent 2013)", "ICU 입실 7,340건 중 순환부전이 생긴 비율. 문헌에서도 약 3분의 1이다 (Vincent 2013)")], ["2.8×", t("in-hospital mortality with circulatory failure (29.6% vs 10.4%)", "순환부전이 생긴 환자의 원내 사망률은 29.6%, 아닌 환자는 10.4%")], ["5 h", t("median time from ICU admission to onset", "입실 후 발병까지 걸린 시간의 중앙값. 대부분 일찍 온다")]];
  p0.forEach(([b, l], i) => { card(s, 0.6 + i * 4.1, 1.65, 3.85, 2.0); stat(s, 0.92 + i * 4.1, 1.82, 3.3, b, l, H.red, 44); });
  outline(s, 0.6, 3.85, 12.13, 1.6);
  text(s, t("DEFINITION  ·  HYLAND ET AL., NAT MED 2020", "정의  ·  HYLAND ET AL., NAT MED 2020"), { x: 0.95, y: 4.02, w: 11, h: 0.3, fontSize: 10.5, bold: true, color: H.ink2, charSpacing: CS });
  text(s, [{ text: "Lactate ≥ 2 mmol/L", options: { bold: true, color: H.red } }, { text: t("   and   ", "   이면서   "), options: { color: H.ink2 } },
           { text: t("MAP ≤ 65 mmHg  or  vasopressor / inotrope", "MAP ≤ 65 mmHg  또는  승압제·강심제"), options: { bold: true } }], { x: 0.95, y: 4.32, w: 11.5, h: 0.5, fontSize: 22 });
  text(s, t("Tissues starved of oxygen (lactate), while blood pressure is falling or being propped up by drugs. We moved the paper's 5-minute definition onto a 1-hour grid.", "조직에 산소가 모자라다는 신호(lactate)에, 혈압이 떨어졌거나 약으로 혈압을 받치고 있는 상태가 겹친 것. 논문의 5분 단위 정의를 1시간 단위로 옮겨 썼다."),
       { x: 0.95, y: 4.92, w: 11.4, h: 0.4, fontSize: 12.5, color: H.ink2 });
  takeaway(s, t("It develops within hours and is treated with titratable therapies (fluids and vasopressors), so all three questions — when, who and how — lead to concrete clinical actions.",
                "몇 시간 안에 나빠지고, 수액과 승압제처럼 용량을 조절하는 치료가 분명하다. 그래서 언제·누구·어떻게의 답이 모두 실제 진료 행동으로 이어진다."),
           0.6, 5.62, 12.13, 1.15, t("WHY CIRCULATORY FAILURE", "왜 순환부전인가"));
  s.addNotes("왜 순환부전인지부터 말씀드리겠습니다. ICU stay의 34%가 순환부전을 겪고, 문헌에서도 약 3분의 1입니다. 사망률은 2.8배입니다. 흔하고 치명적인 질환은 AKI처럼 다른 것도 있지만, 순환부전은 몇 시간 안에 나빠지고 수액과 승압제처럼 용량을 조절하는 치료가 분명합니다. 그래서 예측, 유형, 치료 세 질문이 모두 실제 진료 행동으로 이어집니다. 발병 중앙값이 입실 5시간이라 대부분 일찍 옵니다. 순환부전은 Hyland 2020 Nature Medicine 논문의 정의를 따랐습니다: lactate 2 이상이면서 평균동맥압 65 이하이거나 승압제를 쓰는 상태입니다.");

  s = content(SEC0, "00", t("WHY CIRCULATORY FAILURE", "왜 순환부전인가"), t("Of four candidates, only circulatory failure has both a clear label and a clear treatment", "네 후보 중 라벨과 치료 행동이 모두 분명한 건 순환부전뿐이었다"), null);
  const why = [["1", t("Common and deadly", "흔하고 치명적"), t("1 in 3 ICU stays, 2.8× mortality. Necessary but not enough: AKI is common and deadly too", "ICU 셋 중 하나, 사망률 2.8배. 다만 흔하고 치명적인 질환은 AKI 등 여럿이라 필요조건일 뿐이다")],
               ["2", t("Clear, titratable treatment", "치료 수단이 분명"), t("Fluid and vasopressor doses change hourly, so the MDP question is a real bedside decision", "수액·승압제 용량을 시간마다 조절한다. MDP 질문이 실제 진료 결정과 같다")],
               ["3", t("Clear definition", "정의가 명확"), t("Lactate, MAP and vasopressors are all in the data (Hyland 2020)", "lactate, MAP, 승압제 세 요소가 모두 데이터에 있다 (Hyland 2020)")],
               ["4", t("Moves in hours", "시간 단위로 진행"), t("Median onset 5 h after admission, so an 8-h forecast can trigger action", "발병 중앙값이 입실 5시간이라, 8시간 예측이 실제 행동으로 이어진다")]];
  why.forEach(([n, h1, d], i) => {
    const x = 0.6 + i * 3.07, key = i === 1;
    card(s, x, 1.6, 2.92, 1.75, key ? H.ink : H.card);
    text(s, n, { x: x + 0.22, y: 1.74, w: 0.4, h: 0.4, fontSize: 20, bold: true, color: key ? H.accentOnDark : H.red });
    text(s, key ? t("DECISIVE", "결정적 이유") : "", { x: x + 0.7, y: 1.83, w: 2.0, h: 0.25, fontSize: 9.5, bold: true, color: H.accentOnDark, charSpacing: CS });
    text(s, h1, { x: x + 0.22, y: 2.15, w: 2.55, h: 0.35, fontSize: 14.5, bold: true, color: key ? "FFFFFF" : H.ink });
    text(s, d, { x: x + 0.22, y: 2.53, w: 2.55, h: 0.8, fontSize: 11.5, color: key ? H.onDark : H.ink2 });
  });
  const cf = (v) => ({ text: v, options: { bold: true, color: H.red, fill: { color: H.redSoft } } });
  const hd = (v, on) => ({ text: v, options: { bold: true, fontSize: 10.5, color: on ? H.red : H.ink2, fill: { color: on ? H.redSoft : H.card } } });
  const rowsW = [
    [t("Frequency · mortality", "빈도 · 사망"), t("34%, 2.8× (our data)", "34%, 사망률 2.8배 (우리 데이터)"), t("Common, high mortality", "흔함, 사망률 높음"), t("~10% of ICU admissions, ~40% die (LUNG SAFE)", "ICU 입실의 약 10%, 사망 약 40% (LUNG SAFE)"), t("Common", "흔함")],
    [t("Label definition", "라벨 정의"), t("Clear: lactate, MAP, vasopressors", "명확 (lactate, MAP, 승압제)"), t("Baseline creatinine is tricky", "기준 크레아티닌 정하기가 까다롭다"), t("Sparse P/F, no imaging", "P/F가 성기고 영상 소견이 없다"), t("Infection onset is hard to time", "감염 시점 추정이 복잡하다")],
    [t("Pace · horizon", "진행 · 예측 구간"), t("Hours · 8 h", "시간 단위 · 8시간"), t("Slower · 24 h", "느림 · 24시간"), t("Hours to days", "시간~일"), t("Hours to days", "시간~일")],
    [t("Task 4 action", "Task 4 행동"), t("Fluid × vasopressor dose (standard design)", "수액 × 승압제 용량 (표준 설계)"), t("Weak: dialysis or not", "약함: 투석 여부 정도"), t("Ventilator settings (little data)", "호흡기 설정 (데이터 부족)"), t("Antibiotics + circulatory support", "항생제 + 순환 치료")],
    [t("Key papers", "근거 논문"), "Hyland 2020, Komorowski 2018", "KDIGO 2012, Tomašev 2019", "LUNG SAFE 2016", "Sepsis-3 (Singer 2016)"]];
  s.addTable([[hd(t("CRITERION", "기준")), hd(t("CIRCULATORY FAILURE", "순환부전"), true), hd("AKI"), hd("ARDS"), hd(t("SEPSIS", "패혈증"))],
              ...rowsW.map((r) => r.map((c, j) => (j === 1 ? cf(c) : { text: c, options: { color: j === 0 ? H.ink2 : H.ink, bold: j === 0 } })))],
    { x: 0.6, y: 3.6, w: 12.13, colW: [1.9, 2.75, 2.5, 2.6, 2.38], rowH: 0.44, fontSize: 11.5, color: H.ink, valign: "middle", margin: [0.04, 0.1, 0.04, 0.1],
      border: [{ type: "none" }, { type: "none" }, { type: "solid", pt: 0.75, color: H.line }, { type: "none" }] });
  caption(s, t("Septic shock is a subset of circulatory failure, so choosing sepsis means the same patients under a harder definition.",
               "패혈증성 쇼크는 순환부전에 포함되어, 패혈증을 고르면 같은 환자군을 더 복잡한 정의로 다루게 된다."), 0.6, 6.4, 12.13);
  s.addNotes("왜 순환부전을 골랐는지 말씀드리겠습니다. 흔하고 치명적이라는 건 필요조건일 뿐입니다. AKI처럼 흔하고 치명적인 질환은 여럿 있습니다. 결정적인 이유는 치료 수단입니다. 수액과 승압제는 시간마다 용량을 조절하니, 4시간마다 얼마나 줄지라는 MDP 질문이 실제 진료 결정과 같습니다. AKI는 신장을 직접 고치는 약이 없어 행동이 투석 여부 정도로 약해집니다. 또 정의의 세 요소가 모두 데이터에 있고, 몇 시간 안에 진행해서 8시간 예측이 행동으로 이어집니다. 네 후보 중 라벨과 치료 행동이 모두 분명한 건 순환부전뿐이었습니다.");

  s = content(SEC0, "00", t("ROADMAP", "발표 흐름"), t("We follow three questions in the order a patient lives them", "환자가 겪는 순서 그대로, 세 가지 질문을 따라간다"), null);
  const ry = 2.0;
  s.addShape(pres.shapes.LINE, { x: 0.9, y: ry + 0.3, w: 11.6, h: 0, line: { color: H.line, width: 3, endArrowType: "triangle" } });
  s.addShape(pres.shapes.OVAL, { x: 4.92, y: ry + 0.14, w: 0.32, h: 0.32, fill: { color: H.red }, line: { color: "FFFFFF", width: 2 } });
  text(s, t("onset", "발병"), { x: 4.58, y: ry - 0.3, w: 1.0, h: 0.3, fontSize: 12, bold: true, color: H.red, align: "center" });
  const road = [[fa.FaBell, "02", t("Before onset · WHEN?", "발병 전 · 언제?"), t("Can we see circulatory failure coming 8 hours ahead?", "8시간 전에 순환부전을 알아챌 수 있나?"), "Task 2"],
                [fa.FaUsers, "03", t("At onset · WHO?", "발병 순간 · 누구?"), t("Which kind of circulatory failure is this?", "이 환자는 어떤 유형의 순환부전인가?"), "Task 3"],
                [fa.FaSyringe, "04", t("After onset · HOW?", "발병 후 · 어떻게?"), t("How much fluid and vasopressor should be given?", "수액과 승압제를 얼마나 줘야 하나?"), "Task 4"]];
  for (let i = 0; i < 3; i++) {
    const x = 0.6 + i * 4.1, [ic, n, h1, q, tk] = road[i];
    card(s, x, ry + 0.8, 3.85, 2.55);
    await circleIcon(s, ic, x + 0.3, ry + 1.1, 0.6, H.red);
    text(s, n, { x: x + 3.0, y: ry + 1.12, w: 0.6, h: 0.4, fontSize: 18, bold: true, color: H.muted, align: "right" });
    text(s, h1, { x: x + 0.3, y: ry + 1.88, w: 3.3, h: 0.4, fontSize: 17, bold: true });
    text(s, q, { x: x + 0.3, y: ry + 2.33, w: 3.3, h: 0.6, fontSize: 13.5, color: H.ink2 });
    text(s, tk, { x: x + 0.3, y: ry + 2.95, w: 3.3, h: 0.3, fontSize: 11, bold: true, color: H.muted });
  }
  card(s, 0.6, 5.65, 12.13, 1.05, H.ink);
  text(s, [{ text: "01   ", options: { color: H.accentOnDark, bold: true } }, { text: t("All three stand on one data foundation (Task 1), and for each answer we checked ", "세 답은 모두 같은 데이터 토대(Task 1) 위에 있고, 답마다 "), options: { color: "FFFFFF" } },
           { text: t("how far it can be trusted.", "얼마나 믿을 수 있는지"), options: { color: H.accentOnDark, bold: true } }, { text: t("", " 함께 확인했다."), options: { color: "FFFFFF" } }], { x: 0.95, y: 5.98, w: 11.5, h: 0.45, fontSize: 16 });
  s.addNotes("환자 시간 순서대로 세 질문을 던졌습니다. 발병 전에는 언제 올지, 발병 순간에는 어떤 유형인지, 발병 후에는 어떻게 치료할지. 그 밑에는 데이터 토대가 있고, 모든 답마다 얼마나 믿을 수 있는지를 함께 측정했습니다.");

  s = content(SEC0, "00", t("RESEARCH QUESTION", "연구 질문"), t("Same disease as the course example, but a different question and more depth", "주제는 수업 예시와 같지만, 묻는 질문과 파고든 깊이가 다르다"), null);
  card(s, 0.6, 1.65, 5.95, 2.65);
  text(s, t("COURSE EXAMPLE  ·  PRACTICE CODE", "수업 예시  ·  실습 코드"), { x: 0.9, y: 1.88, w: 5.4, h: 0.3, fontSize: 10.5, bold: true, color: H.muted, charSpacing: CS });
  bullets(s, [t("Predict circulatory failure 8 h ahead, cluster the first 72 h, learn a fluid × vasopressor MDP", "순환부전 8시간 예측, 입실 72시간 표현형, 수액 × 승압제 MDP"),
              t("Each task runs on its own", "세 과제가 각자 따로 돈다"),
              t("Goal: run the pipeline end to end", "목표는 파이프라인을 끝까지 돌려 보는 것")], { x: 0.9, y: 2.3, w: 5.4, h: 1.9, fontSize: 14 });
  card(s, 6.78, 1.65, 5.95, 2.65, H.ink);
  text(s, t("OUR QUESTION", "우리 질문"), { x: 7.08, y: 1.88, w: 5.4, h: 0.3, fontSize: 10.5, bold: true, color: H.accentOnDark, charSpacing: CS });
  bullets(s, [t("Tie the three tasks to one anchor, the onset: when will it come, what type is it, how should that type be treated", "세 과제를 발병 시점 하나로 잇는다. 언제 올까, 어떤 유형인가, 그 유형은 어떻게 치료할까"),
              t("Measure how far each answer can be trusted, as part of the result", "각 답을 얼마나 믿어도 되는지를 결과의 일부로 잰다")], { x: 7.08, y: 2.3, w: 5.4, h: 1.9, fontSize: 14, color: "FFFFFF" });
  text(s, t("WHAT ONLY DIGGING INTO THE DATA SHOWED", "데이터를 직접 파고들어서 나온 것"), { x: 0.6, y: 4.55, w: 12, h: 0.3, fontSize: 10.5, bold: true, color: H.ink2, charSpacing: CS });
  [["88%", t("of crystalloid rows were drug carriers. Splitting them out revealed vasopressor-only decisions (0% → 16.7%)", "crystalloid 기록 중 운반 수액의 비율. 분리하자 '승압제만 쓴 결정'이 0%에서 16.7%로 드러났다")],
   ["0.020", t("AUPRC in fully normal patients: we took the 0.95 AUROC apart instead of showing it off", "완전히 정상인 환자에서의 AUPRC. AUROC 0.95를 자랑하는 대신 어디서 오는지 분해했다")],
   ["Task 3 → 4", t("Onset phenotypes reused to compare AI and clinicians type by type", "발병 시점 유형별로 AI와 의사를 비교해 두 과제를 이었다")]]
    .forEach(([b, l], i) => { card(s, 0.6 + i * 4.1, 4.95, 3.85, 1.8); stat(s, 0.88 + i * 4.1, 5.1, 3.3, b, l, H.red, 26); });
  s.addNotes("주제는 수업 예시인 순환부전 그대로입니다. 그래서 차별점은 주제가 아니라 질문과 깊이에 있습니다. 실습은 세 과제를 따로 돌리지만, 저희는 발병 시점 하나로 세 과제를 이었고, 각 답을 얼마나 믿을 수 있는지를 결과로 측정했습니다. 데이터를 직접 파고들어서 운반 수액을 찾았고, 높은 성능이 어디서 오는지 분해했고, 표현형을 치료 비교에 다시 썼습니다.");

  s = content(SEC0, "00", t("WHAT WE CHANGED", "실습과 달라진 점"), t("We did not run the practice code as is: we tested its defaults on our data", "실습 코드를 그대로 돌리지 않고, 기본값을 우리 데이터로 검증해 바꿨다"), null);
  table(s, [t("ITEM", "항목"), t("PRACTICE DEFAULT", "실습 기본값"), t("OUR CHOICE", "우리 선택"), t("WHY", "이유")], [
    [t("Unknown state", "판단 불가 상태"), t("Missing counted as 'absent'", "결측이면 '없음'으로 간주"), t("Kept unknown; label rule adapted", "판단 불가로 두고 라벨 규칙을 조정"), t("Missing is not normal", "결측은 정상이 아니다")],
    ["SOFA", t("Missing component scores 0 (normal)", "결측 성분을 0점(정상)으로"), t("Component variables used directly", "SOFA 대신 성분 변수를 직접"), t("Same reason", "같은 이유")],
    [t("Scaling and imputation", "정규화·대입"), t("Pretrained scaler", "사전학습 scaler"), t("Fitted on train only", "train에서만 fit"), t("No test leakage", "test 정보 누수 방지")],
    [t("Fluid", "수액"), t("All rows summed", "기록 그대로 합산"), t("Carrier fluid (88%) split out", "운반 수액(88%) 분리"), t("Found in the data", "데이터에서 발견")],
    [t("Alarm silencing", "경보 억제"), t("1 h", "1시간"), t("4 h", "4시간"), t("1 h silencing does nothing on a 1-h grid", "1시간 격자에선 1시간 억제가 효과 없음")],
    [t("Deep learning", "딥러닝 학습"), t("3 epochs (demo)", "3 epoch (시연용)"), t("Up to 15 epochs, early stop on val AUPRC", "최대 15 epoch, 검증 AUPRC로 조기 종료"), t("Demo settings underfit", "시연 설정은 학습 부족")],
    [t("Reading performance", "성능 해석"), t("Lactate on top = plausible", "lactate 상위 = 그럴듯함"), t("Stratify by state, drop lactate", "상태별 층화, lactate 절제 실험"), t("Find where accuracy comes from", "성능이 어디서 오는지 확인")],
    [t("Phenotype anchor", "표현형 기준 시점"), t("First 72 h or hourly", "입실 72시간 또는 시간별"), t("First 12 h after onset, circulatory failure only", "발병 후 12시간, 순환부전 환자만"), t("Links Task 3 to Task 4", "Task 3과 4를 잇기 위해")],
    [t("MDP states", "MDP 상태"), t("64 (mini data)", "64개 (mini 데이터)"), t("100", "100개"), t("19,059 train transitions, ~190 per state", "train 전이 19,059개, 상태당 약 190개")],
    [t("Policy evaluation", "정책 평가"), "WIS", t("WIS + WDR + softmax policy + reward sensitivity", "WIS + WDR + softmax 정책 + 보상 민감도"), t("Check ESS ≈ 1 from several angles", "ESS ≈ 1 문제를 여러 방향에서 확인")]],
    { x: 0.6, y: 1.6, w: 12.13, colW: [2.1, 3.0, 3.73, 3.3], rowH: 0.4, fontSize: 11.5 });
  caption(s, t("Practice defaults from the course practice config and TA demo. Every choice is logged with its evidence in docs/decisions.md.", "실습 기본값은 실습 config와 조교 시연 기준. 결정마다 근거를 docs/decisions.md에 한 줄씩 남겼다."), 0.6, 6.15, 12.13);
  s.addNotes("실습 코드를 그대로 돌리지 않았습니다. 실습은 판단 불가 상태와 SOFA 결측을 정상으로 처리하고, 사전학습 scaler를 씁니다. 저희는 결측을 정상으로 보지 않았고, 정규화는 train에서만 fit했습니다. 수액 기록의 88%가 운반 수액이라는 걸 찾아 분리했고, 표현형을 발병 시점 기준으로 바꿔 치료 비교와 이었습니다. 정책 평가는 WIS에 WDR, softmax 정책, 보상 민감도를 더했습니다.");

  // =========================================================== 1. Data
  const SEC1 = t("1 · Data", "1 · 데이터");
  pres.addSection({ title: SEC1 });
  divider(SEC1, "01", 0, t("Data foundation", "데이터 토대"), t("Six scattered EHR tables, turned into one clean hourly time series a model can read", "흩어진 원본 기록 여섯 테이블을, 모델이 읽을 수 있는 1시간 단위 시계열로 바꿨다"));
  s = content(SEC1, "01", t("DATA  ·  PREPROCESSING", "데이터  ·  전처리"), t("We turned 93 million records into one hourly table per ICU stay", "9,300만 줄의 기록을 입실마다 한 시간 단위로 정리했다"), 0);
  const steps = [[t("6 tables", "6개 테이블"), t("93 M observations, read by itemid filter only", "9,300만 행에서 필요한 항목만 골라 읽었다")],
                 [t("39 concepts", "변수 39개"), t("d_items search; merge items with same unit and distribution", "단위와 분포가 같은 항목은 하나로 묶었다")],
                 [t("Cleaning", "정제"), t("13.4 M → 11.1 M records; outliers set to missing", "1,344만 건을 1,113만 건으로. 이상값은 지우지 않고 결측으로")],
                 [t("1-h grid", "1시간 grid"), t("958,110 rows; past-only fill, capped per variable", "958,110행. 빈칸은 과거 값으로만, 변수별 기한 안에서 채움")],
                 [t("Labels", "라벨"), t("370,471 prediction hours; 1.30% positive", "예측 시점 370,471개, 그중 1.30%가 양성")]];
  steps.forEach(([h1, d], i) => {
    const x = 0.6 + i * 2.45;
    s.addShape(pres.shapes.CHEVRON, { x, y: 1.65, w: 2.42, h: 0.6, fill: { color: i === 1 ? H.red : H.ink }, line: { color: "FFFFFF", width: 1.5 } });
    text(s, h1, { x: x + 0.3, y: 1.8, w: 1.85, h: 0.32, fontSize: 13.5, bold: true, color: "FFFFFF", align: "center" });
    text(s, d, { x: x + 0.1, y: 2.38, w: 2.25, h: 0.75, fontSize: 11.5, color: H.ink2 });
  });
  fit(s, "eda_refining_waterfall.png", 0.6, 3.25, 6.9, 3.6, { left: true });
  card(s, 7.8, 3.3, 4.93, 3.45);
  heading(s, t("What the data taught us", "들여다보니 보인 것들"), 8.1, 3.52, 4.4);
  bullets(s, [
    t("All 819,205 rows without a time turned out to be orders, so we dropped them", "시각이 없는 81만 9천 행은 전부 처방(order) 기록이라 뺐다"),
    t("88% of crystalloid rows were drug carriers (median 50 mL), so we counted them apart from resuscitation fluid", "crystalloid 기록의 88%는 약을 섞어 주는 운반 수액(중앙값 50 mL)이라, 소생 수액과 따로 셌다"),
    t("Weight was missing from the static table, so we took it from observations", "체중은 static 표에 없어서 observation에서 찾아 붙였다"),
    t("No urine record does not mean zero urine, so we left it missing", "소변 기록이 없다고 소변이 0인 건 아니다. 결측으로 두었다"),
  ], { x: 8.1, y: 3.98, w: 4.4, h: 2.7, fontSize: 12.5 });
  s.addNotes("핵심 작업은 d_items에 concept 매핑이 없어서 39개 임상 변수를 itemid와 직접 연결한 것입니다. 정제는 이상값을 지우지 않고 결측으로 바꿨습니다. 데이터를 들여다보며 발견한 것이 중요합니다. order 기록은 시각이 없는 행과 정확히 같은 집합이었고, crystalloid 기록의 88%는 약물 희석·운반 수액이었습니다. 이걸 분리하지 않으면 뒤의 치료 정책 해석이 틀어집니다.");

  s = content(SEC1, "01", t("DATA  ·  EXPLORATION", "데이터  ·  탐색"), t("Labs come only twice a day, so we never filled gaps with zeros", "검사는 하루 두 번 남짓이라, 빈칸을 0으로 메우지 않았다"), 0);
  fit(s, "eda_measurement_intervals.png", 0.6, 1.6, 4.3, 4.45);
  fit(s, "eda_missingness.png", 5.05, 1.6, 4.3, 4.45);
  caption(s, t("4,000 patients, median age 66, 60% male, 90% emergency admissions, median ICU stay 71 h", "환자 4,000명, 나이 중앙값 66세, 남성 60%, 응급 입원 90%, ICU 재원 중앙값 71시간"), 0.6, 6.2, 8.75);
  card(s, 9.6, 1.65, 3.13, 5.1);
  heading(s, t("Design choices it forced", "그래서 이렇게 설계했다"), 9.88, 1.88, 2.7);
  bullets(s, [
    t("Lactate is missing in 95% of hours, 67% even after a 12-h fill", "lactate는 95%의 시간에 값이 없고, 12시간을 채워도 67%가 빈다"),
    t("Fill limits follow each variable's measurement interval (vitals 4 h, labs 12–24 h)", "빈칸은 변수마다 평소 측정 간격만큼만 채웠다 (vital 4시간, lab 12–24시간)"),
    t("Measured?, count and time-since-last enter every model", "측정했는지, 몇 번 했는지, 얼마나 지났는지도 모델에 넣었다"),
    t("Label lactate uses the paper's interpolation, never as a feature", "논문식 lactate 보간값은 정답을 만들 때만 쓰고 입력으로는 쓰지 않았다"),
  ], { x: 9.88, y: 2.35, w: 2.65, h: 4.3, fontSize: 12.5 });
  s.addNotes("vital은 매시간, lab은 하루 두 번 측정되고, lactate는 시간의 95%가 결측입니다. 그래서 변수별 측정 간격에 맞춰 forward-fill 상한을 정했고, 측정 횟수와 마지막 측정 후 시간을 모든 모델에 넣었습니다. 측정 자체가 의사의 걱정을 반영하기 때문입니다.");

  s = content(SEC1, "01", t("DATA  ·  LABELS", "데이터  ·  정답 라벨"), t("Each hour, the model looks back 12 h and predicts a first onset in the next 8 h", "모델은 매시간 지난 12시간을 보고, 8시간 안에 순환부전이 올지 맞힌다"), 0);
  card(s, 0.6, 1.65, 7.0, 2.0);
  const tx0 = 0.95, ty0 = 2.15;
  s.addShape(pres.shapes.RECTANGLE, { x: tx0, y: ty0, w: 3.9, h: 0.6, fill: { color: "DCE8F8" }, line: { color: H.blue, width: 1 } });
  text(s, t("Look back 12 h  (model input)", "과거 12시간  (모델 입력)"), { x: tx0, y: ty0 + 0.17, w: 3.9, h: 0.3, fontSize: 12.5, align: "center" });
  s.addShape(pres.shapes.RECTANGLE, { x: tx0 + 3.9, y: ty0, w: 2.4, h: 0.6, fill: { color: H.redSoft }, line: { color: H.red, width: 1 } });
  text(s, t("Horizon 8 h", "예측 구간 8시간"), { x: tx0 + 3.9, y: ty0 + 0.17, w: 2.4, h: 0.3, fontSize: 12.5, align: "center" });
  s.addShape(pres.shapes.LINE, { x: tx0 + 3.9, y: ty0 - 0.15, w: 0, h: 0.9, line: { color: H.ink, width: 2 } });
  text(s, t("t  (prediction time)", "t  (예측 시점)"), { x: tx0 + 3.1, y: ty0 + 0.85, w: 1.6, h: 0.3, fontSize: 12, bold: true, align: "center" });
  bullets(s, [
    t("Eligible t: current state normal, before the first onset, ≥ 1 h after admission", "예측은 지금 정상이고 아직 첫 발병 전이며, 입실 1시간이 지난 시점에서만 한다"),
    t("Label 1 if the first onset falls in (t, t + 8 h]; hours after onset are never predicted ('not at risk' in the practice code)", "8시간 안에 첫 발병이 오면 양성이다. 이미 발병한 뒤는 예측하지 않는다 (실습 용어 not at risk)"),
    t("Lactate between measurements uses the paper's interpolation — for labels only", "측정 사이의 lactate는 논문처럼 보간하되, 정답을 만들 때만 쓴다"),
  ], { x: 0.6, y: 3.95, w: 7.0, h: 1.8, fontSize: 13.5 });
  caption(s, t("Why two states, not three? Lactate is measured only every 5.3 h, so the paper's 'ambiguous' class would swallow most hours.", "논문의 3단계 대신 2단계 정의를 쓴 이유. lactate가 5.3시간에 한 번꼴로 재여서, 논문 방식이면 '판단 불가' 시간이 대부분이 된다."), 0.6, 6.1, 7.0);
  const lab = [["370,471", t("eligible prediction hours", "모델이 예측하는 시점 수")], ["1.30%", t("positive  (train 1.27 · val 1.55 · test 1.18%)", "8시간 안에 순환부전이 온 시점 (train 1.27, val 1.55, test 1.18%)")],
               ["0.24%", t("positive under the paper's three-state rule, too few to learn from, so kept as a sensitivity analysis", "논문 규칙 그대로면 양성이 이만큼뿐이라 학습이 어렵다. 민감도 분석으로 남겼다")]];
  lab.forEach(([b, l], i) => { card(s, 7.9, 1.65 + i * 1.72, 4.83, 1.55); stat(s, 8.2, 1.8 + i * 1.72, 4.3, b, l, H.red, 30); });
  s.addNotes("예측 시점 t에서 과거 12시간을 보고, 다음 8시간 안에 첫 발병이 오면 양성입니다. 발병 이후 시점은 예측하지 않습니다. 예측 가능 시간은 37만 개, 양성은 1.3%입니다. 논문의 3-state 정의를 그대로 쓰면 양성이 0.24%로 학습할 수 없어, 2-state를 주 분석으로 쓰고 3-state는 민감도 분석으로 남겼습니다.");

  // =========================================================== 2. WHEN
  const SEC2 = t("2 · When?", "2 · 언제?");
  pres.addSection({ title: SEC2 });
  divider(SEC2, "02", 1, t("Before onset, when will it come?", "발병 전, 언제 올까?"), t("We pitted five models against each other, then asked why the winner works so well", "다섯 모델을 겨뤄 보고, 가장 잘 맞힌 모델이 왜 잘 맞는지 네 방향에서 따져 봤다"));
  s = content(SEC2, "02", t("BEFORE ONSET  ·  DESIGN", "발병 전  ·  예측 설계"), t("Five models compared under one leakage-safe protocol", "정답이 새어 들지 않게 막고, 다섯 모델을 같은 조건에서 비교했다"), 1);
  const models = [["Logistic regression", t("Baseline; L2, C chosen on validation AUPRC", "가장 단순한 기준선. L2, C는 검증셋으로 골랐다")], ["LightGBM", t("Gradient boosting; best in Hyland 2020", "Hyland 2020에서 가장 좋았던 gradient boosting")],
    ["LSTM", t("circEWS architecture with masks and time deltas", "circEWS 구조에 측정 여부와 경과 시간을 함께 넣었다")], ["GRU-D", t("Che 2018: decays toward the mean when data are missing", "값이 비면 평균 쪽으로 서서히 돌아가는 RNN (Che 2018)")],
    ["Transformer", t("Zerveas 2021 time-series encoder", "시계열용 Transformer 인코더 (Zerveas 2021)")]];
  models.forEach(([n, d], i) => {
    const x = 0.6 + i * 2.45;
    card(s, x, 1.65, 2.3, 2.15, i === 1 ? H.ink : H.card);
    text(s, i === 0 ? t("BASELINE", "기준선") : (i === 1 ? t("BEST", "최고 성능") : t("DEEP LEARNING", "딥러닝")), { x: x + 0.22, y: 1.82, w: 1.9, h: 0.25, fontSize: 9.5, bold: true, color: i === 1 ? H.accentOnDark : H.muted, charSpacing: CS });
    text(s, n, { x: x + 0.22, y: 2.1, w: 1.95, h: 0.4, fontSize: 15, bold: true, color: i === 1 ? "FFFFFF" : H.ink });
    text(s, d, { x: x + 0.22, y: 2.6, w: 1.9, h: 1.1, fontSize: 11.5, color: i === 1 ? H.onDark : H.ink2 });
  });
  const proto = [[fa.FaLayerGroup, t("Inputs", "입력"), t("250 features: last, mean, min, max, slope and count over 12 h + static. Deep models: 12 × 59 sequence with masks", "지난 12시간의 최근값, 평균, 최소, 최대, 기울기, 측정 횟수 등 250개. 딥러닝에는 12×59 시퀀스를 그대로 넣었다")],
    [fa.FaUserShield, t("Split", "분할"), t("Patients 70 / 15 / 15 (seed 383). Imputation, scaling, thresholds and calibrators fitted without the test set", "환자 단위로 70/15/15 분할 (seed 383). 대입, 스케일, 임계값, 보정은 모두 test를 보지 않고 정했다")],
    [fa.FaRulerHorizontal, t("Metrics", "지표"), t("AUROC, AUPRC, recall, precision at the validation max-F1 threshold; 1,000 patient-level bootstrap CIs", "AUROC, AUPRC, recall, precision. 임계값은 검증셋 F1 기준, 신뢰구간은 환자 단위 bootstrap 1,000회")]];
  for (let i = 0; i < 3; i++) {
    const x = 0.6 + i * 4.1;
    outline(s, x, 4.15, 3.85, 2.6);
    await circleIcon(s, proto[i][0], x + 0.28, 4.42, 0.52);
    text(s, proto[i][1], { x: x + 0.95, y: 4.5, w: 2.7, h: 0.4, fontSize: 15, bold: true });
    text(s, proto[i][2], { x: x + 0.28, y: 5.15, w: 3.3, h: 1.5, fontSize: 12.5, color: H.ink2 });
  }
  s.addNotes("모델은 LR 기준선, LightGBM, 딥러닝 세 개입니다. 입력은 12시간 창의 요약 통계, 딥러닝은 12시간 시퀀스입니다. 분할은 환자 단위이고 모든 fit은 test 없이 했습니다. 같은 환자의 시점은 상관되어 있으므로 신뢰구간은 환자 단위 bootstrap으로 계산했습니다.");

  s = content(SEC2, "02", t("BEFORE ONSET  ·  PERFORMANCE", "발병 전  ·  성능"), t("LightGBM was most accurate; deep learning did not do better", "가장 잘 맞힌 건 LightGBM이었고, 딥러닝은 앞서지 못했다"), 1);
  table(s, [t("MODEL", "모델"), "AUROC  [95% CI]", "AUPRC  [95% CI]", "RECALL", "PRECISION"], [
    ["Logistic regression", "0.936  [0.910–0.956]", "0.327  [0.252–0.415]", "0.38", "0.39"], ["LightGBM", "0.951  [0.932–0.965]", "0.351  [0.287–0.420]", "0.46", "0.35"],
    ["LSTM", "0.928  [0.903–0.948]", "0.251  [0.186–0.339]", "0.36", "0.30"], ["GRU-D", "0.936  [0.913–0.955]", "0.302  [0.233–0.382]", "0.38", "0.36"],
    ["Transformer", "0.909  [0.878–0.934]", "0.205  [0.146–0.278]", "0.32", "0.30"]], { x: 0.6, y: 1.6, w: 12.13, colW: [3.2, 3.0, 3.0, 1.4, 1.53], rowH: 0.36, fontSize: 13 }, 1);
  caption(s, t("Test set: 51,590 hours, 607 positive (1.18%). A random model scores AUPRC 0.012.", "test 51,590시간 중 양성 607개 (1.18%). 아무렇게나 찍으면 AUPRC는 0.012다."), 0.6, 3.85, 12.13);
  fit(s, "pred_roc_pr.png", 0.6, 4.2, 7.4, 2.7, { left: true });
  takeaway(s, t("Labs are seen once or less per 12-h window, so sequences add little over summaries. GRU-D, which models missingness, is the best deep model — and GBM beat deep models in Hyland 2020 too.",
                "12시간 동안 검사가 한 번 있을까 말까 해서, 순서를 읽는 딥러닝이 얻을 게 적었다. 그나마 결측을 직접 다루는 GRU-D가 가장 나았고, Hyland 2020에서도 GBM이 앞섰다."), 7.6, 4.25, 5.13, 2.5);
  s.addNotes("test에서 LightGBM이 AUROC 0.951, AUPRC 0.351로 가장 좋았습니다. 양성 비율이 1.2%라 무작위 AUPRC는 0.012입니다. 딥러닝은 기준선을 넘지 못했는데, 12시간 창에서 lab은 한 번 이하로 관측되어 시퀀스 모델의 이점이 작습니다. 그 중에서는 결측을 직접 다루는 GRU-D가 가장 좋았습니다.");

  s = content(SEC2, "02", t("BEFORE ONSET  ·  RESULT CHECK", "발병 전  ·  결과 점검"), t("It scores well not from leakage but because lactate is often already high", "잘 맞은 건 정답이 샌 탓이 아니라, 이미 lactate가 오른 환자가 많아서였다"), 1);
  table(s, [t("STATE AT t (TEST)", "t 시점 현재 상태 (TEST)"), t("HOURS", "시간"), t("POSITIVE", "양성"), "AUROC", "AUPRC"], [
    [t("All three criteria normal", "세 기준 모두 정상"), "35,813", "44  (0.12%)", "0.934", "0.020"],
    [t("Lactate ≥ 2 only", "lactate ≥ 2만 충족"), "1,427", "399  (28%)", "0.720", "0.526"],
    [t("MAP ≤ 65 or vasopressor only", "MAP ≤ 65 또는 승압제만"), "14,350", "164  (1.1%)", "0.915", "0.173"]], { x: 0.6, y: 1.65, w: 7.05, colW: [2.75, 1.0, 1.35, 0.95, 1.0] }, 1);
  fit(s, "pred_ablation_lactate.png", 0.6, 3.4, 7.05, 3.4);
  card(s, 7.95, 1.65, 4.78, 3.35);
  heading(s, t("Four checks", "네 방향에서 확인했다"), 8.22, 1.85, 4.2);
  bullets(s, [
    t("Structure. The code stops if label, diagnosis, death or onset columns reach the input", "구조. 라벨·진단·사망·발병 시각 열이 입력에 섞이면 코드가 멈춘다"),
    t("Timing. Looking only after 12 h of stay, AUROC is still 0.937", "시점. 입실 12시간 이후만 따로 봐도 AUROC 0.937이다"),
    t("State. 66% of positives come from hours when lactate was already above 2", "상태. 양성의 66%는 이미 lactate가 2를 넘은 시간에서 나왔다"),
    t("Ablation. Without lactate, overall AUROC drops from 0.951 to 0.934, but not within a state", "절제. lactate를 빼면 전체는 0.951에서 0.934로 내려가지만, 같은 상태 안에서는 그대로다"),
  ], { x: 8.22, y: 2.3, w: 4.3, h: 2.65, fontSize: 12.5 });
  takeaway(s, t("A ranking tool for patients already at risk — weak at catching circulatory failure in fully normal patients (AUPRC 0.020).", "이미 위태로운 환자 중 누가 먼저 넘어갈지 줄 세우는 데 강하다. 멀쩡해 보이던 환자의 순환부전은 거의 못 잡는다 (AUPRC 0.020)."), 7.95, 5.2, 4.78, 1.55);
  s.addNotes("AUROC 0.951은 누수 의심 기준 0.95를 넘어서 네 가지로 점검했습니다. 구조적으로 금지 열은 assert로 막혀 있고, 입실 12시간 이후만 봐도 0.937입니다. 핵심은 상태별 층화입니다. 양성의 66%는 이미 lactate가 2 이상인 시간에서 나오고, 이 군의 28%가 8시간 안에 넘어갑니다. lactate feature를 빼면 전체 AUROC는 0.934로 떨어지지만 같은 상태 안에서는 변하지 않습니다. 그래서 이 모델은 이미 위험한 환자 중 언제 넘어갈지 순위를 매기는 도구입니다.");

  s = content(SEC2, "02", t("BEFORE ONSET  ·  ALARMS", "발병 전  ·  경보"), t("Two in three onsets got an alarm, but mostly only an hour ahead", "순환부전 셋 중 둘은 경보가 먼저 울렸지만, 대개 한 시간 전이었다"), 1);
  fit(s, "pred_lead_time.png", 0.6, 1.6, 7.3, 4.6, { top: true });
  caption(s, t("Alarms: 0.18 per patient-day; 37% are followed by onset within 8 h (LightGBM).", "경보는 환자당 하루 0.18번 울렸고, 그중 37%가 8시간 안에 실제 발병으로 이어졌다 (LightGBM)."), 0.6, 6.35, 7.3);
  card(s, 8.2, 1.65, 4.53, 3.3);
  heading(s, t("What an hour buys", "한 시간이면 무엇을 할 수 있나"), 8.48, 1.87, 4.0);
  bullets(s, [
    t("Median lead time 1 h; only 27% of onsets get an alarm ≥ 2 h ahead", "경보가 앞선 시간은 중앙값 1시간. 2시간 넘게 앞선 경우는 27%뿐이다"),
    t("Half of onsets come within 5 h of admission, leaving little time to predict", "발병의 절반이 입실 5시간 안에 와서, 애초에 예측할 시간이 짧다"),
    t("Enough time to reassess at the bedside or ready a vasopressor, not to fix the cause", "다시 진찰하고 승압제를 준비할 시간은 되지만, 원인을 바로잡기에는 짧다"),
  ], { x: 8.48, y: 2.33, w: 4.0, h: 2.55, fontSize: 12.5 });
  takeaway(s, t("It won't warn hours ahead. Use it to pick out high-lactate patients who are about to tip over.", "몇 시간 앞선 조기 경보로 쓰기는 어렵다. lactate가 오른 환자 중 곧 넘어갈 사람을 골라내는 데 맞다."), 8.2, 5.15, 4.53, 1.6);
  s.addNotes("언제를 묻는다면, 경보 대부분은 약 1시간 전에야 울립니다. LightGBM은 발병의 69%에서 8시간 안에 경보를 울렸지만, 2시간 이상 앞선 경보는 27%, 4시간 이상은 21%였습니다. 발병의 절반이 입실 5시간 안에 오기 때문이기도 합니다. 1시간이면 침상 재평가나 승압제 준비는 가능하지만 원인 교정에는 짧습니다.");

  s = content(SEC2, "02", t("BEFORE ONSET  ·  RELIABILITY", "발병 전  ·  신뢰도"), t("After recalibration risks match reality, and performance is even across groups", "보정을 거치면 예측 확률이 실제와 맞고, 환자군 사이 차이도 크지 않다"), 1);
  fit(s, "pred_calibration.png", 0.6, 1.6, 12.13, 3.25);
  const cal = [["0.0033 → 0.0021", t("LightGBM calibration error (ECE) before → after Platt / isotonic, fitted on validation", "LightGBM의 보정 오차(ECE). 검증셋으로 보정하자 이만큼 줄었다")],
               ["0.93–0.99", t("AUROC across sex, age band, ICU type and admission type (appendix A2)", "성별, 나이, ICU 유형, 입원 유형으로 나눠 본 AUROC 범위 (부록 A2)")],
               [t("Weaker in", "상대적 약점"), t("women (0.934 vs 0.963), surgical/trauma ICU (AUPRC 0.21), Black patients (AUPRC 0.20)", "여성(0.934 대 0.963), 외과·외상 ICU(AUPRC 0.21), 흑인 환자(AUPRC 0.20)에서 조금 낮다")]];
  cal.forEach(([b, l], i) => { const x = 0.6 + i * 4.1; card(s, x, 5.05, 3.85, 1.7); stat(s, x + 0.28, 5.2, 3.3, b, l, i === 2 ? H.amber : H.red, 24); });
  s.addNotes("보정 전 LightGBM은 위험을 과소 예측했고, validation으로 fit한 보정 후 ECE가 0.0033에서 0.0021로 줄었습니다. 성별·나이·ICU 유형별 AUROC는 0.93에서 0.99로 비슷했지만, 여성과 외과·외상 ICU, 흑인 환자에서 상대적으로 낮았습니다.");

  s = content(SEC2, "02", t("BEFORE ONSET  ·  INTERPRETATION", "발병 전  ·  해석"), t("The model weighs lactate, blood pressure and oxygen need", "모델은 lactate와 혈압, 산소 요구량을 보고 위험을 읽는다"), 1);
  fit(s, "pred_shap_global.png", 0.6, 1.6, 7.2, 5.2);
  card(s, 8.1, 1.65, 4.63, 3.25);
  heading(s, t("Reading the model", "모델이 본 것"), 8.38, 1.87, 4.1);
  bullets(s, [
    t("After time since admission, lactate (last, 12-h max) dominates", "입실 후 시간 다음으로 lactate 최근값과 12시간 최대값이 가장 크게 작용했다"),
    t("Higher FiO2, lower SBP and lower temperature raise risk", "산소를 더 많이 쓸수록, 수축기 혈압과 체온이 낮을수록 위험이 올라간다"),
    t("Directions agree with the circulatory failure definition and sepsis physiology", "순환부전의 정의, 패혈증의 생리와 같은 방향이다"),
  ], { x: 8.38, y: 2.33, w: 4.1, h: 2.5, fontSize: 12.5 });
  takeaway(s, t("In logistic regression the number of lactate tests is a top coefficient: how often clinicians order lactate is itself a warning sign (Agniel 2018).",
                "LR에서는 lactate를 몇 번 쟀는지가 상위 계수였다. 의사가 자꾸 재 본다는 것 자체가 이미 경고다 (Agniel 2018)."), 8.1, 5.1, 4.63, 1.65);
  s.addNotes("SHAP으로 보면 입실 후 시간 다음으로 lactate 최근값과 최대값이 위험을 끌어올리고, 산소 요구 증가, 혈압·체온 하강이 뒤따릅니다. LR에서는 lactate 측정 횟수가 상위 계수인데, 의사가 lactate를 자주 잰다는 것 자체가 경고 신호입니다. Agniel 2018이 같은 현상을 보고했습니다.");

  s = content(SEC2, "02", t("BEFORE ONSET  ·  PATIENT EXAMPLE", "발병 전  ·  환자 사례"), t("In a real patient, the alarm fired before blood pressure fell below 65", "한 환자를 따라가 보면, 혈압이 무너지기 전에 경보가 먼저 울렸다"), 1);
  fit(s, "pred_patient_timeline.png", 0.6, 1.6, 12.13, 4.55);
  caption(s, t("Test patient chosen by a fixed rule (largest rise in risk in the 8 h before onset, onset ≥ 24 h) — not hand-picked. Right: SHAP contributions at the peak.",
               "test 환자 중 발병 전 8시간 동안 위험이 가장 크게 오른 사람을 규칙대로 골랐다 (발병 24시간 이후, 임의 선택 아님). 오른쪽은 위험이 가장 높던 시점에 무엇이 작용했는지 보여 준다."), 0.6, 6.3, 12.13);
  s.addNotes("고정 규칙으로 고른 test 환자입니다. lactate가 오르면서 위험도가 올라가고, 평균동맥압이 65 아래로 떨어지고 승압제를 시작하기 전에 경보가 울렸습니다. 오른쪽은 그 시점에 위험을 끌어올린 요인입니다.");

  // =========================================================== 3. WHO
  const SEC3 = t("3 · Who?", "3 · 누구?");
  pres.addSection({ title: SEC3 });
  divider(SEC3, "03", 2, t("At onset, who is this patient?", "발병 순간, 어떤 환자인가?"), t("Circulatory failure looks different in different patients, so we grouped them by their first 12 hours", "같은 순환부전이라도 환자마다 다르다. 발병 후 12시간의 몸 상태로 환자를 묶어 봤다"));
  s = content(SEC3, "03", t("AT ONSET  ·  PHENOTYPES", "발병 순간  ·  환자 유형"), t("The first 12 hours after onset split circulatory failure into four types", "발병 후 12시간을 보면, 순환부전은 네 가지 모습으로 나뉜다"), 2);
  fit(s, "pheno_cf_profiles.png", 0.6, 1.6, 12.13, 4.6);
  caption(s, t("2,491 onset stays · physiology only (treatment and sedation-affected GCS left out, so treatment can be compared afterwards) · KMeans, k = 4 (best silhouette for k ≥ 3)",
               "순환부전 입실 2,491건. 처치와 진정제 영향을 받는 GCS는 빼고 생리 변수만 써서, 처치는 나중에 결과로 비교할 수 있게 했다. KMeans, k = 4 (k ≥ 3 중 silhouette 최고)."), 0.6, 6.35, 12.13);
  s.addNotes("발병 순간 누구인가를 보기 위해, 순환부전 환자 2,491명을 발병 후 12시간의 생리 변수로만 묶었습니다. 처치는 입력에서 빼서 나중에 결과로 비교할 수 있게 했습니다. 네 유형이 나왔습니다: 경증·소변 보존, 심신 저혈압, 간–응고장애, 중증 대사성 쇼크입니다.");

  s = content(SEC3, "03", t("AT ONSET  ·  PROGNOSIS AND USE", "발병 순간  ·  예후와 활용"), t("Same diagnosis, but mortality ranges from 14% to 54% by type", "같은 순환부전이어도 유형에 따라 사망률은 14%부터 54%까지 벌어진다"), 2);
  const ph = [[t("Mild, urine preserved", "경증·소변 보존"), "51%", t("lactate 2.9 · urine 1.0 L/12 h · 57% cardiac ICU (post-op)", "lactate 2.9 · 소변 1.0 L/12h · 심장 ICU 57% (수술 후)"), "14%"],
              [t("Cardiorenal hypotension", "심신(cardiorenal) 저혈압"), "24%", t("age 74 · creatinine 2.5 · low urine · heart failure 61%", "74세 · creatinine 2.5 · 소변 감소 · 심부전 61%"), "41%"],
              [t("Liver–coagulopathy", "간–응고장애"), "9%", t("bilirubin 9.9 · platelets 66 · severe liver disease 72%", "bilirubin 9.9 · 혈소판 66 · 중증 간질환 72%"), "47%"],
              [t("Severe metabolic shock", "중증 대사성 쇼크"), "15%", t("lactate 8.2 · pH 7.16 · P/F 119 · cardiac arrest 16%", "lactate 8.2 · pH 7.16 · P/F 119 · 심정지 16%"), "54%"]];
  ph.forEach(([n, p, d, m], i) => {
    const y = 1.65 + i * 1.29;
    card(s, 0.6, y, 7.45, 1.15, i === 0 ? H.card : H.redSoft);
    text(s, n, { x: 0.9, y: y + 0.17, w: 3.9, h: 0.38, fontSize: 16, bold: true });
    text(s, p + t(" of stays", "의 환자"), { x: 4.75, y: y + 0.21, w: 1.5, h: 0.3, fontSize: 11.5, color: H.ink2 });
    text(s, d, { x: 0.9, y: y + 0.62, w: 5.5, h: 0.4, fontSize: 12, color: H.ink2 });
    text(s, m, { x: 6.3, y: y + 0.12, w: 1.5, h: 0.6, fontSize: 30, bold: true, color: i === 0 ? H.ink2 : H.red, align: "right" });
    text(s, t("mortality", "원내 사망"), { x: 6.3, y: y + 0.76, w: 1.5, h: 0.25, fontSize: 10, color: H.muted, align: "right" });
  });
  const vv = [["0.12", t("silhouette. Boundaries overlap, as in Seymour 2019", "silhouette. 경계는 겹친다 (Seymour 2019도 마찬가지)")], ["0.77", t("bootstrap ARI. Resampling brings back the same four groups", "bootstrap ARI. 다시 뽑아도 같은 네 군이 나온다")]];
  vv.forEach(([b, l], i) => { card(s, 8.35 + i * 2.25, 1.65, 2.13, 1.85); stat(s, 8.58 + i * 2.25, 1.82, 1.75, b, l, H.ink, 28); });
  card(s, 8.35, 3.7, 4.38, 3.05);
  heading(s, t("How to use it", "어떻게 쓸 수 있나"), 8.62, 3.92, 3.9);
  bullets(s, [t("Treat cardiorenal and liver types as high-risk even when lactate is only moderate", "심신 저혈압과 간–응고장애는 lactate가 높지 않아도 고위험으로 본다"),
              t("Cardiorenal: watch fluid overload; consider earlier vasopressors", "심신 저혈압에서는 수액 과부하를 조심하고 승압제를 일찍 고려한다"),
              t("We also built admission-day risk groups (9–43% mortality, appendix A1)", "입실 첫날 기준 위험군(사망률 9–43%)도 만들었다 (부록 A1)")],
          { x: 8.62, y: 4.38, w: 3.95, h: 2.3, fontSize: 12.5 });
  s.addNotes("같은 순환부전이라도 환자와 예후가 전혀 다릅니다. 경증 군은 대부분 심장수술 후 일시적 저관류로 사망률 14%입니다. 심신 저혈압과 간–응고장애는 lactate가 중간인데도 사망률이 41–47%입니다. silhouette는 0.12로 경계가 겹치지만, bootstrap ARI 0.77로 같은 구조가 반복됩니다.");

  // =========================================================== 4. HOW
  const SEC4 = t("4 · How?", "4 · 어떻게?");
  pres.addSection({ title: SEC4 });
  divider(SEC4, "04", 3, t("After onset, how should we treat it?", "발병 후, 어떻게 치료할까?"), t("We learned how to dose fluid and vasopressors from 2,334 patients, then asked honestly whether to trust it", "환자 2,334명의 기록에서 수액과 승압제 쓰는 법을 배우고, 그 결과를 믿어도 되는지 따져 봤다"));
  s = content(SEC4, "04", t("AFTER ONSET  ·  POLICY DESIGN", "발병 후  ·  정책 설계"), t("We learned a policy that picks fluid and vasopressor doses every 4 hours", "4시간마다 수액과 승압제를 얼마나 줄지 고르는 정책을 학습했다"), 3);
  const mdp = [[fa.FaProcedures, t("States", "상태"), t("100 KMeans clusters of 20 vitals and labs per 4-h block + 2 terminal states", "4시간마다 임상 변수 20개를 KMeans로 묶은 100개 상태와 종료 상태 2개")],
    [fa.FaSyringe, t("Actions", "행동"), t("Resuscitation fluid (5 bins) × max NE-equivalent (5 bins) = 25; carrier fluid excluded", "소생 수액 5단계와 승압제 5단계를 조합한 25가지. 운반 수액은 뺐다")],
    [fa.FaHeartbeat, t("Reward", "보상"), t("+100 hospital survival, −100 death at the end of the trajectory", "치료 궤적이 끝날 때 생존하면 +100, 사망하면 −100")],
    [fa.FaClock, t("Decision interval", "결정 간격"), t("4 h, from onset − 4 h to onset + 48 h", "4시간마다, 발병 4시간 전부터 48시간 후까지")],
    [fa.FaFlagCheckered, t("Terminal states", "종료 상태"), t("Survival and death (absorbing)", "생존과 사망. 한번 들어가면 나오지 않는다")],
    [fa.FaPercent, t("Discount", "할인율"), "γ = 0.99"]];
  for (let i = 0; i < 6; i++) {
    const x = 0.6 + (i % 3) * 4.1, y = 1.65 + Math.floor(i / 3) * 1.95;
    card(s, x, y, 3.85, 1.75);
    await circleIcon(s, mdp[i][0], x + 0.28, y + 0.27, 0.52);
    text(s, mdp[i][1], { x: x + 0.95, y: y + 0.33, w: 2.7, h: 0.4, fontSize: 16, bold: true });
    text(s, mdp[i][2], { x: x + 0.28, y: y + 0.95, w: 3.35, h: 0.75, fontSize: 13.5, color: H.ink2 });
  }
  takeaway(s, t("Solved by policy iteration on training patients. Only state–action pairs seen ≥ 5 times are allowed (1,053), so the policy never recommends unobserved treatment. Design: Komorowski et al., Nat Med 2018.",
                "학습 환자로 전이확률을 추정해 policy iteration으로 풀었다. 5번 이상 관측된 (상태, 행동) 1,053쌍만 허용해, 실제로 본 적 없는 처치는 권하지 않는다. 설계는 Komorowski 2018 (Nat Med)을 따랐다."), 0.6, 5.6, 12.13, 1.15);
  s.addNotes("발병 후 어떻게 치료할지를 MDP로 풀었습니다. Komorowski 2018 AI Clinician 설계를 따랐고, 상태는 임상 변수 클러스터 100개, 행동은 소생 수액 5단계 곱하기 승압제 5단계, 보상은 원내 생존 +100, 사망 −100, 할인율 0.99입니다. 앞에서 발견한 운반 수액은 행동에서 뺐고, 관측되지 않은 처치로 외삽하지 않도록 5번 이상 관측된 처치만 허용했습니다.");

  s = content(SEC4, "04", t("AFTER ONSET  ·  AI VS CLINICIANS", "발병 후  ·  의사와 비교"), t("As lactate rises, the AI shifts from fluid to vasopressors", "lactate가 오를수록 AI는 수액보다 승압제 쪽으로 기울었다"), 3);
  fit(s, "rl_action_heatmaps.png", 0.6, 1.6, 7.7, 3.4);
  fit(s, "rl_actions_by_severity.png", 0.6, 5.05, 7.7, 1.85);
  const ag = [["35%", t("of 4-h decisions match on vasopressor dose (18% on fluid)", "4시간 결정 중 승압제 용량이 의사와 같았던 비율 (수액은 18%)")],
              ["2.0 → 2.3", t("vasopressor level in the highest-lactate quartile, clinician → AI (fluid 1.8 → 1.65)", "lactate가 가장 높은 4분의 1에서 의사와 AI의 승압제 단계 (수액은 1.8과 1.65)")],
              ["16.7%", t("of clinician decisions used a vasopressor without resuscitation fluid, hidden until we split out carrier fluid", "의사가 소생 수액 없이 승압제만 쓴 결정. 운반 수액을 분리하기 전에는 0%로 보였다")]];
  ag.forEach(([b, l], i) => { card(s, 8.6, 1.65 + i * 1.72, 4.13, 1.58); stat(s, 8.88, 1.8 + i * 1.72, 3.6, b, l, H.red, 28); });
  s.addNotes("왼쪽이 의사와 정책의 행동 분포입니다. 의사와 승압제 용량이 일치한 결정은 35%입니다. lactate가 가장 높은 사분위에서 정책은 의사보다 승압제를 더, 수액을 덜 권했습니다. 운반 수액을 분리하기 전에는 의사가 승압제를 쓸 때 늘 수액을 함께 준 것처럼 보였는데, 분리하고 나니 16.7%는 승압제만 쓴 결정이었습니다. 데이터 정제가 치료 해석을 바꾼 사례입니다.");

  s = content(SEC4, "04", t("AFTER ONSET  ·  BY PHENOTYPE", "발병 후  ·  유형별 비교"), t("The AI departs most from clinicians in the liver and cardiorenal types", "AI와 의사의 판단은 간–응고장애와 심신 저혈압에서 가장 크게 갈렸다"), 3);
  fit(s, "rl_policy_by_phenotype.png", 0.6, 1.6, 8.0, 3.2);
  table(s, [t("TYPE (TASK 3)", "유형 (TASK 3)"), t("MORTALITY (n)", "사망률 (n)"), t("VASOPRESSOR", "승압제"), t("FLUID", "수액")], [
    [t("Liver–coagulopathy", "간–응고장애"), "52%  (60)", "1.34 → 1.77", "1.47 → 1.02"], [t("Cardiorenal hypotension", "심신 저혈압"), "43%  (176)", "1.40 → 1.82", "1.41 → 1.75"],
    [t("Severe metabolic shock", "중증 대사성 쇼크"), "42%  (102)", "2.33 → 2.33", "1.85 → 1.56"], [t("Mild, urine preserved", "경증·소변 보존"), "13%  (375)", "0.93 → 0.99", "1.43 → 1.63"]],
    { x: 0.6, y: 4.9, w: 8.0, colW: [3.0, 1.2, 1.9, 1.9], rowH: 0.34 });
  caption(s, t("Mean dose level 0–4, clinician → AI. Validation + test only (713), so mortality differs from the all-patient slide.", "평균 용량 단계(0–4), 의사 → AI. 검증·평가 환자 713명만 써서, 전체 2,491명 기준인 유형 슬라이드와 사망률이 다르다."), 0.6, 6.7, 8.0);
  card(s, 8.9, 1.65, 3.83, 3.3);
  heading(s, t("Clinical reading", "임상적으로 보면"), 9.18, 1.87, 3.3);
  bullets(s, [
    t("Liver–coagulopathy: more vasopressor and less fluid, which fits the vasodilatory shock of liver failure", "간–응고장애에서는 승압제를 늘리고 수액을 줄였다. 간부전의 혈관확장성 쇼크를 생각하면 말이 된다"),
    t("Severe metabolic shock: same vasopressor, less fluid", "중증 대사성 쇼크에서는 승압제는 그대로, 수액만 줄였다"),
  ], { x: 9.18, y: 2.35, w: 3.35, h: 2.5, fontSize: 13.5, paraSpaceAfter: 12 });
  takeaway(s, t("Cardiorenal: more fluid despite heart failure and low urine. That needs expert review.", "심신 저혈압은 심부전에 소변도 줄었는데 수액을 늘렸다. 전문의 검토가 필요하다."), 8.9, 5.15, 3.83, 1.6);
  s.addNotes("Task 3의 유형별로 의사와 정책을 비교하면, 차이는 간–응고장애와 심신 저혈압에서 가장 큽니다. 이 표는 검증·평가 환자 713명 기준이라 앞 슬라이드의 전체 사망률과 조금 다릅니다. 간–응고장애에서는 승압제를 늘리고 수액을 줄였는데, 간부전의 혈관확장성 쇼크를 생각하면 그럴듯합니다. 하지만 심신 저혈압에서는 심부전과 소변 감소가 있는데도 수액을 늘렸고, 이건 의심스러워서 전문가 검토가 필요합니다.");

  s = content(SEC4, "04", t("AFTER ONSET  ·  EVALUATION", "발병 후  ·  효과 평가"), t("But there is no evidence yet that the policy is better", "하지만 이 정책이 더 낫다고 말할 근거는 아직 없다"), 3);
  fit(s, "rl_dose_difference_mortality.png", 0.6, 1.6, 7.6, 2.5);
  table(s, [t("POLICY (328 TEST PATIENTS)", "정책 (TEST 328명)"), "WIS  [95% CI]", "ESS", "WDR"], [
    [t("Clinician (observed)", "의사 (관측)"), "37.1  [28, 45]", "328", "—"], [t("AI policy", "AI 정책"), "88.6  [56, 98]", "1.0", "104.6  (!)"],
    [t("Softmax AI (τ = 20)", "softmax AI (τ = 20)"), "86.3  [42, 89]", "2.7", "66.9"],
    [t("Random supported action", "무작위 허용 행동"), "84.3  [12, 88]", "1.8", "70.9"]], { x: 0.6, y: 4.2, w: 7.6, colW: [3.0, 2.0, 1.0, 1.6], rowH: 0.34 }, 1);
  caption(s, t("Values run from −100 to +100, so a WDR above 100 shows the estimator is unstable. A softer, stochastic policy still keeps ESS below 3.", "가치는 −100에서 +100 사이라, 100을 넘는 WDR은 추정이 불안정하다는 뜻이다. 정책을 확률적으로 풀어도 ESS는 3을 넘지 않았다."), 0.6, 6.05, 7.6);
  card(s, 8.5, 1.65, 4.23, 5.1, H.amberSoft);
  await circleIcon(s, fa.FaExclamationTriangle, 8.78, 1.9, 0.52, H.amber);
  heading(s, t("Reasons for caution", "섣불리 믿으면 안 되는 이유"), 9.45, 2.0, 3.2);
  bullets(s, [
    t("Mortality looks lowest near the AI dose, but sicker patients get more drug, so this is confounded", "권고 용량에 가까울수록 사망률이 낮아 보이지만, 중환자일수록 약을 많이 받으니 교란이 섞여 있다"),
    t("The policy value rests on effectively one patient (ESS 1), and the doubly robust WDR is unstable", "정책 가치 평가가 사실상 환자 한 명의 기록에 기댄다 (ESS 1). WDR도 불안정하다"),
    t("Adding lactate and MAP rewards (Raghu 2017) changes 90% of recommendations, so the policy hinges on reward design (Jeter 2019)", "lactate·MAP 개선을 중간 보상으로 넣으면 권고의 90%가 바뀐다. 보상 설계에 크게 흔들린다 (Jeter 2019)"),
    t("The practice demo's MDP also chose less fluid, so this lean may come from the method, not the patients", "실습 시연의 MDP도 수액을 덜 골랐다. 데이터가 아니라 방법의 경향일 수 있다"),
  ], { x: 8.78, y: 2.7, w: 3.7, h: 3.95, fontSize: 13, paraSpaceAfter: 10 });
  s.addNotes("그럼 이 정책을 믿을 수 있을까요. 권고 용량과 가까운 환자의 사망률이 가장 낮은 U자 곡선이 나오지만, 중증 환자가 많이 받는 교란이 섞여 있습니다. 정책 가치 평가는 유효 표본이 1개로 붕괴했고, WDR은 이론상 불가능한 100 초과 값을 냈습니다. lactate와 혈압 개선을 중간 보상으로 넣으면 행동의 90%가 바뀝니다. Jeter 2019가 AI Clinician에 대해 지적한 바로 그 문제입니다. 그래서 정책이 의사보다 낫다고 주장하지 않습니다.");

  s = content(SEC4, "04", t("AFTER ONSET  ·  DISCUSSION", "발병 후  ·  논의"), t("The direction fits guidelines, but it needs far more validation before use", "방향은 가이드라인과 맞지만, 병상에 쓰기까지는 갈 길이 멀다"), 3);
  const cols = [[fa.FaCheckCircle, t("Clinically plausible", "임상적으로 그럴듯한 점"), H.teal, H.tealSoft, [t("Vasopressors over fluid as lactate rises, in line with SSC 2021, CLOVERS and CLASSIC", "lactate가 오를수록 수액보다 승압제. SSC 2021, CLOVERS·CLASSIC과 같은 방향"), t("Liver type: vasopressor first", "간부전 유형에서는 승압제를 먼저"), t("Never recommends unobserved actions", "본 적 없는 처치는 권하지 않는다")]],
    [fa.FaExclamationTriangle, t("Limitations", "한계"), H.amber, H.amberSoft, [t("Confounding by indication; 100 states cannot capture severity", "중증일수록 치료를 더 받는 교란. 상태 100개로는 중증도를 다 담지 못한다"), t("Unstable off-policy evaluation; reward-sensitive policy", "정책 평가가 불안정하고, 보상 설계에 민감하다"), t("Single centre; 4-h totals only", "한 병원 데이터, 4시간 총량만 봤다")]],
    [fa.FaFlask, t("Evidence still needed", "더 필요한 근거"), H.blue, H.blueSoft, [t("External validation (eICU, HiRID)", "다른 병원 데이터로 검증 (eICU, HiRID)"), t("Clinician review of disagreements by phenotype", "AI와 의사가 엇갈린 사례를 전문의가 검토"), t("A silent prospective trial, then an RCT", "진료에 개입하지 않는 전향적 시험, 그다음 무작위 임상시험")]]];
  for (let i = 0; i < 3; i++) {
    const x = 0.6 + i * 4.1, [ic, h1, col, soft, items] = cols[i];
    card(s, x, 1.65, 3.85, 3.75, soft);
    await circleIcon(s, ic, x + 0.3, 1.95, 0.58, col);
    text(s, h1, { x: x + 1.05, y: 2.07, w: 2.7, h: 0.4, fontSize: 16, bold: true });
    bullets(s, items, { x: x + 0.3, y: 2.85, w: 3.3, h: 2.45, fontSize: 14, paraSpaceAfter: 12 });
  }
  takeaway(s, t("Read the AI policy as a list of hypotheses for clinicians to check — not as a prescription that replaces them.", "AI 정책은 의사를 대신하는 처방이 아니라, 전문의가 검토할 가설 목록으로 읽어야 한다."), 0.6, 5.6, 12.13, 1.15);
  s.addNotes("lactate가 오를수록 수액보다 승압제를 쓰는 방향은 SSC 2021 가이드라인과 CLOVERS·CLASSIC 시험의 방향과 같아 그럴듯합니다. 하지만 적응증 교란, 불안정한 평가, 보상 민감성이라는 한계가 있습니다. 임상에 쓰려면 외부 검증, 유형별 불일치 사례의 전문의 검토, 조용한 전향적 배포, 그리고 무작위 임상시험이 필요합니다.");

  // =========================================================== 5. Conclusion
  const SEC5 = t("5 · Conclusion", "5 · 결론");
  pres.addSection({ title: SEC5 });
  divider(SEC5, "05", "all", t("So, what can we trust?", "그래서, 무엇을 믿을 수 있나?"),
          t("The three answers, and how far each one holds up, on one page", "세 질문의 답과, 각 답을 얼마나 믿어도 되는지 한 장에 모았다"));
  s = content(SEC5, "05", t("CONCLUSION", "결론"), t("'When' is reliable, 'who' is useful, 'how' is still a hypothesis", "'언제'는 믿을 만하고, '누구'는 쓸 만하며, '어떻게'는 아직 가설이다"), null);
  const concl = [[fa.FaBell, t("WHEN?  Before onset", "언제?  발병 전"), t("LightGBM AUROC 0.951, AUPRC 0.351. It caught 69% of onsets, mostly an hour ahead: a way to rank patients whose lactate is already rising.", "LightGBM AUROC 0.951, AUPRC 0.351. 발병의 69%를 미리 잡았지만 대개 1시간 전이다. lactate가 오른 환자 중 누가 먼저 넘어갈지 가리는 도구다."),
                  t("High", "높음"), t("leakage checks · CIs · ablation", "누수 점검 · CI · 절제 실험"), H.teal, H.tealSoft],
                 [fa.FaUsers, t("WHO?  At onset", "누구?  발병 순간"), t("Four circulatory-failure types with 14–54% mortality; cardiorenal and liver types are high-risk despite moderate lactate.", "순환부전은 사망률 14–54%의 네 유형으로 나뉜다. 심신·간 유형은 lactate가 높지 않아도 위험하다."),
                  t("Moderate", "중간"), t("stable (ARI 0.77) · overlapping", "안정적 (ARI 0.77) · 경계 겹침"), H.amber, H.amberSoft],
                 [fa.FaSyringe, t("HOW?  After onset", "어떻게?  발병 후"), t("Leans toward vasopressors as lactate rises, and departs most from clinicians in the high-risk liver and cardiorenal types.", "lactate가 오를수록 승압제 쪽으로 기운다. 고위험인 간–응고장애와 심신 저혈압에서 의사와 가장 많이 달랐다."),
                  t("Low", "낮음"), t("hypothesis · ESS 1 · reward-sensitive", "가설 수준 · ESS 1 · 보상 민감"), H.red, H.redSoft]];
  text(s, t("TRUST", "신뢰 수준"), { x: 9.95, y: 1.48, w: 2.55, h: 0.25, fontSize: 10, bold: true, color: H.muted, charSpacing: CS, align: "center" });
  for (let i = 0; i < 3; i++) {
    const y = 1.8 + i * 1.62, [ic, h1, body, lvl, why, col, soft] = concl[i];
    card(s, 0.6, y, 12.13, 1.45);
    await circleIcon(s, ic, 0.9, y + 0.45, 0.56, H.ink);
    text(s, h1, { x: 1.7, y: y + 0.22, w: 2.6, h: 0.42, fontSize: 17, bold: true });
    text(s, body, { x: 4.3, y: y + 0.24, w: 5.3, h: 1.1, fontSize: 14 });
    s.addShape(pres.shapes.ROUNDED_RECTANGLE, { x: 9.95, y: y + 0.25, w: 2.55, h: 0.95, rectRadius: 0.1, fill: { color: soft }, line: { color: col, width: 1.25 } });
    text(s, lvl, { x: 9.95, y: y + 0.31, w: 2.55, h: 0.42, fontSize: 18, bold: true, color: col, align: "center" });
    text(s, why, { x: 10.0, y: y + 0.75, w: 2.45, h: 0.36, fontSize: 10.5, color: H.ink2, align: "center" });
  }
  caption(s, t("Trust was measured, not assumed: patient-level CIs, leakage asserts, stratification, ablation and sensitivity analyses.", "신뢰도는 가정하지 않고 직접 쟀다. 환자 단위 신뢰구간, 누수 검사, 층화, 절제, 민감도 분석으로."), 0.6, 6.6, 12.13);
  s.addNotes("정리합니다. 언제: 발병 전 1시간 정도에 경보를 울리는, lactate가 오른 환자의 순위 도구이고 신뢰도는 높습니다. 누구: 사망률 14–54%의 네 유형이 안정적으로 나오지만 경계는 겹칩니다. 어떻게: 정책 방향은 그럴듯하지만 평가가 불안정해 가설 수준입니다. 각 답의 신뢰도를 가정하지 않고 측정했다는 것이 이 프로젝트의 핵심입니다. 감사합니다.");

  s = content(SEC5, "05", t("REFERENCES", "참고 문헌"), t("References", "참고 문헌"), null);
  const refs = [
    "Vincent JL, De Backer D. Circulatory shock. N Engl J Med 2013.",
    "Bellani G et al. Epidemiology of ARDS in ICUs in 50 countries (LUNG SAFE). JAMA 2016.",
    "KDIGO AKI Work Group. KDIGO guideline for acute kidney injury. Kidney Int Suppl 2012.",
    "Tomašev N et al. Continuous prediction of future acute kidney injury. Nature 2019.",
    "Hyland SL et al. Early prediction of circulatory failure in the ICU using machine learning. Nat Med 2020.",
    "Komorowski M et al. The Artificial Intelligence Clinician learns optimal treatment strategies for sepsis. Nat Med 2018.",
    "Gottesman O et al. Guidelines for reinforcement learning in healthcare. Nat Med 2019.",
    "Jeter R et al. Does the 'Artificial Intelligence Clinician' learn optimal treatment strategies for sepsis? arXiv 2019.",
    "Raghu A et al. Deep reinforcement learning for sepsis treatment. NeurIPS ML4H 2017.",
    "Seymour CW et al. Novel clinical phenotypes for sepsis. JAMA 2019.",
    "Che Z et al. RNNs for multivariate time series with missing values (GRU-D). Sci Rep 2018.",
    "Zerveas G et al. A transformer-based framework for multivariate time series. KDD 2021.",
    "Agniel D, Kohane IS, Weber GM. Biases in EHR data due to processes within the healthcare system. BMJ 2018.",
    "Thomas PS, Brunskill E. Data-efficient off-policy policy evaluation (WDR). ICML 2016.",
    "Goradia S et al. Vasopressor dose equivalence. J Crit Care 2021.  ·  Singer M et al. Sepsis-3. JAMA 2016.",
    "Evans L et al. Surviving Sepsis Campaign 2021.  ·  CLOVERS (NEJM 2023)  ·  CLASSIC (NEJM 2022).",
  ];
  [refs.slice(0, 8), refs.slice(8)].forEach((col, j) => {
    text(s, col.map((r, i) => ({ text: r, options: { breakLine: i < col.length - 1 } })), { x: 0.6 + j * 6.2, y: 1.7, w: 5.9, h: 5.0, fontSize: 11.5, color: H.ink2, paraSpaceAfter: 10 });
  });

  // =========================================================== Appendix
  const SECA = t("Appendix", "부록");
  pres.addSection({ title: SECA });
  divider(SECA, "A", null, t("Appendix", "부록"),
          t("Results that did not fit in the main talk: admission-day risk groups, subgroup performance and labels", "본문에 다 싣지 못한 결과들. 입실 첫날 위험군, 환자군별 성능, 정답 라벨을 모았다"));
  s = content(SECA, "A1", t("APPENDIX  ·  ADMISSION-DAY RISK GROUPS", "부록  ·  입실 첫날 위험군"), t("Admission-day groups separate 9% from 43% mortality, but partly reflect treatment", "입실 첫날로 나눈 다섯 군은 사망률 9–43%를 가르지만, 처치 영향도 받는다"), null);
  fit(s, "pheno_center_heatmap.png", 0.6, 1.6, 7.3, 5.2);
  card(s, 8.2, 1.65, 4.53, 5.1);
  heading(s, t("Five groups, first 24 h (7,191 stays)", "다섯 군, 입실 첫 24시간 (7,191 stay)"), 8.48, 1.87, 4.0);
  bullets(s, [t("Mortality: P1 stable 9% · P2 elderly renal 19% · P3 post-cardiac surgery 10% · P4 liver failure 37% · P5 shock 43%", "사망률은 P1 안정 9%, P2 고령·신기능 19%, P3 심장수술 후 10%, P4 간부전 37%, P5 쇼크 43%"),
              t("Silhouette 0.08–0.09; bootstrap ARI 0.85", "silhouette 0.08–0.09로 경계는 흐리지만, bootstrap ARI 0.85로 안정적이다"),
              t("Inputs include treatment intensity and sedation-affected GCS: re-clustering on physiology only gives ARI 0.35", "입력에 처치 강도와 진정 영향을 받는 GCS가 들어 있어, 생리 변수만으로 다시 묶으면 ARI가 0.35로 떨어진다"),
              t("Use: flag P4–P5 on day one for closer monitoring", "첫날부터 P4·P5는 집중 관찰 대상으로 볼 수 있다")], { x: 8.48, y: 2.4, w: 4.0, h: 4.2, fontSize: 12.5 });
  s = content(SECA, "A2", t("APPENDIX  ·  SUBGROUPS", "부록  ·  환자군별 성능"), t("LightGBM AUROC and AUPRC by subgroup (patient-level bootstrap 95% CI)", "환자군별 LightGBM AUROC·AUPRC (환자 단위 bootstrap 95% CI)"), null);
  fit(s, "pred_subgroups.png", 0.6, 1.6, 12.13, 5.2);
  s = content(SECA, "A3", t("APPENDIX  ·  LABELS", "부록  ·  정답 라벨"), t("Positives are rare and similar across train, validation and test", "양성은 드물고, 학습·검증·평가 데이터의 비율은 비슷하다"), null);
  fit(s, "label_onset_and_prevalence.png", 0.6, 1.8, 12.13, 4.0);
  caption(s, t("Hyland 3-state rule: 0.24% positive (sensitivity analysis). Conservative rule that drops windows with unknown future states: 0.96%.", "Hyland 3단계 규칙이면 양성은 0.24%다 (민감도 분석). 앞으로 판단 불가 시간이 낀 창을 빼는 보수적 규칙이면 0.96%다."), 0.6, 6.1, 12.13);

  fs.mkdirSync(path.dirname(OUT), { recursive: true });
  await pres.writeFile({ fileName: OUT });
  await applyTheme(OUT, THEME);
  require("child_process").execFileSync("python3", [path.join(__dirname, "fix_ea_font.py"), OUT, FONT], { stdio: "inherit" });
  console.log("wrote", OUT);
}

(async () => { for (const lang of ["en", "ko"]) await build(lang); })();
