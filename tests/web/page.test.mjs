/** Tests of the page (web/site/index.html, web/site/app.js) that need no browser: the script and the page name the
 * same elements, every state and every reason has its text, and the files hold nothing that reaches anything but
 * the server of the demo and the bot check, or keeps audio. */

import assert from "node:assert/strict";
import { readFileSync, readdirSync } from "node:fs";
import test from "node:test";

const SITE = new URL("../../web/site/", import.meta.url);
const names = readdirSync(SITE).filter((name) => !name.startsWith(".")); // not what Finder leaves behind
const FILES = Object.fromEntries(names.map((name) => [name, readFileSync(new URL(name, SITE), "utf8")]));
const PAGE = FILES["index.html"];
const APP = FILES["app.js"];
const SERVER = "http://127.0.0.1:8001"; // a server on this machine, until M1b-05 has deployed one
const WIDGET = "https://challenges.cloudflare.com/turnstile/v0/api.js?render=explicit"; // the script of the bot check
const SPEC_07 = readFileSync(new URL("../../docs/spec/07-serving.md", import.meta.url), "utf8");

/** The first group of every match of `pattern` in `text`. */
const all = (text, pattern) => [...text.matchAll(pattern)].map((match) => match[1]);

/** Fail with the name of the file and what was found if `pattern` matches `text`. */
const absent = (name, text, pattern) => assert.equal(text.match(pattern)?.[0], undefined, name);

/** What a visitor reads in `html`: `{name}` where the script writes a number or the address, spaces as a browser
 * shows them. */
const words = (html) =>
  html
    .replace(/<span data-fill="([^"]+)"><\/span>/g, "{$1}")
    .replace('<a id="mail"></a>', "{mail}")
    .replace(/\s+/g, " ")
    .trim();

/** The section of the page for `state`, as text. */
function section(state) {
  const [, rest] = PAGE.split(`<section data-state="${state}"`);
  assert.ok(rest, `no section for the state ${state}`);
  return rest.split("</section>")[0];
}

test("every element that the script asks for by id is on the page, once", () => {
  const ids = all(PAGE, /\sid="([^"]+)"/g);
  assert.deepEqual(ids, [...new Set(ids)]);
  const asked = new Set(all(APP, /\$\("([^"]+)"\)/g));
  assert.ok(asked.size >= 10);
  assert.deepEqual([...asked].filter((id) => !ids.includes(id)), []);
  assert.deepEqual(ids.filter((id) => !asked.has(id)), []); // and the page has no id that nothing uses
});

test("the page has the seven states of the task, and the script shows no other", () => {
  const states = ["available", "queued", "starting", "ready", "conversation", "ended", "closed"];
  assert.deepEqual(all(PAGE, /<section data-state="([^"]+)"/g), states);
  assert.deepEqual(all(PAGE, /<section data-state="([^"]+)" hidden>/g), states.slice(1)); // the first one shows
  const shown = new Set([...all(APP, /\bshow\("([^"]+)"/g), ...all(APP, /\bfinish\("([^"]+)"/g)]);
  assert.deepEqual([...shown].sort(), ["closed", "conversation", "ended", "starting"]);
  assert.match(APP, /\["queued", "starting", "ready"\]\.includes\(session\.state\)/); // these three show as they are
});

test("every reason for which the relay closes (spec 07) has its text, and so has every reason of the page", () => {
  const table = SPEC_07.split("| `reason` | The relay closes when |\n|---|---|\n")[1].split("\n\n")[0];
  const ofRelay = all(table, /^\| `([a-z]+)` \|/gm);
  assert.deepEqual(ofRelay, ["end", "deadline", "silence", "sequence", "stale", "protocol", "ticket", "engine"]);
  const ofPage = [...all(APP, /\bleave\("([^"]+)"\)/g), ...all(PAGE, /data-leave="([^"]+)"/g)];
  assert.deepEqual([...new Set(ofPage)].sort(), ["cancelled", "connection", "end", "suspended"]);
  // A wait that admission ended: on a countdown of the head (spec 07, "While the head is built"), or else.
  assert.deepEqual(all(APP, /\bfinish\("ended", ([^)\n]*"[^)\n]*)\)/g), ['counted ? "expired" : "ticket"']);
  const texts = all(section("ended"), /data-reason="([^"]+)"/g);
  assert.deepEqual([...texts].sort(), [...new Set([...ofRelay, ...ofPage, "expired"])].sort());
  assert.equal(texts.at(-1), "connection"); // the text for a reason that the page does not know
});

test("the reasons for which admission refuses a visitor have their texts, and any other reason has one", () => {
  // The refusals of the admission API that a visitor can meet. `origin`, `mismatch`, `request` and `unknown` are
  // faults of the deployment or of the page: they get the last text, as a reason that the page does not know does.
  const texts = all(section("closed"), /data-reason="([^"]+)"/g);
  assert.deepEqual(texts, ["budget", "closed", "quota", "full", "bot", "other"]);
});

test("the day's cap and the quota have the owner's sentences, and say when the visitor may come again", () => {
  const said = Object.fromEntries(
    [...section("closed").matchAll(/<p data-reason="([^"]+)">([^]*?)<\/p>/g)].map(([, reason, html]) => [reason, words(html)]),
  );
  // The owner's words, character for character (2026-12-10); the script writes the time and the number.
  assert.equal(said.budget, "本日の利用枠がなくなりました。次は{reset}（あなたの時間）から使えます。");
  const quota = "本日ご利用いただける回数（{visitor_sessions} 回）を使い切りました。次は{reset}（あなたの時間）から使えます。";
  assert.equal(said.quota, quota);
});

test("the page states the limits of a session of spec 07 from the numbers of the script, and none in fixed words", () => {
  const [, cap, quiet] = SPEC_07.match(/^\| 4 \| Session \| (\d+) s cap, .*, (\d+) s without speech/m);
  const [, sessions] = SPEC_07.match(/^\| 5 \| Visitor \| (\d+) sessions per visitor hash per day/m);
  const [, head, most] = SPEC_07.match(/^\| 4 \| Session \| .*\(estimate ([\d.]+) s\).* at most (\d+) s for the head/m);
  const numbers = `session_s: ${cap}, silence_s: ${quiet}, visitor_sessions: ${sessions}, head_s: ${head}, head_wait_s: ${most}`;
  const defaults = `const limits = { ${numbers} };`;
  assert.equal(APP.split("\n").filter((line) => line.startsWith("const limits = ")).join(), defaults);
  // The terms: the cap in minutes, or in seconds if it is no whole number of them, and the silence in seconds.
  const units = '<span id="minutes">分</span><span id="seconds" hidden>秒</span>';
  const [terms] = section("available").split(/<\/?li>/).filter((item) => item.includes("最長"));
  assert.equal(
    words(terms.replace(units, "{unit}")),
    "1 回の会話は最長 {session} {unit}です。{silence_s} 秒間あなたの声が聞こえないと、会話は自動的に終了します。",
  );
  const [silence] = all(section("ended"), /<p data-reason="silence">([^]*?)<\/p>/g);
  assert.equal(words(silence), "{silence_s} 秒間声が聞こえなかったため、会話を終了しました。"); // the reason `silence`
  // No other text counts minutes, seconds or sessions, but for one conversation, "one more time" of the owner's line
  // of the head, and the three minutes of a cold start.
  assert.deepEqual(all(PAGE, /(\d+\s*(?:分|秒|回))/g), ["1 回", "1回", "3 分"]);
});

test("the owner's contact is one line below the states, and its address is in no file of the site", () => {
  const [, line] = PAGE.match(/<\/section>\s*<!--[^>]*-->\s*<p id="contact" hidden>([^]*?)<\/p>\s*<!--/);
  assert.equal(words(line), "もっと試したい方は {mail} までメールでご連絡ください。"); // the owner's words (2026-12-10)
  // The script joins the address from parts when it shows the line (tests/web/app.test.mjs): simple harvesters
  // find none. And no phone number, anywhere.
  const [, name, host, ending] = APP.match(/^const CONTACT = \["(\w+)", "(\w+)", "(\w+)"\];$/m);
  assert.deepEqual(all(APP, /(`[^`]*@[^`]*`)/g), ["`${name}@${host}.${ending}`"]); // joined once, there
  for (const [file, text] of Object.entries(FILES)) {
    assert.ok(!text.includes(`${name}@${host}.${ending}`), file);
    absent(file, text, /[\w.-]+@[\w-]+\.[a-z]/i); // nor any other address
    absent(file, text, /\btel:|\+\d{1,3}[ -]?\d{1,4}[ -]\d|\b0\d{1,4}-\d{1,4}-\d{3,4}\b|\b0\d{9,10}\b/);
  }
  absent("index.html", PAGE, /mailto:|@/);
});

test("the page takes for speech what the relay takes for speech (spec 07)", () => {
  const [level] = all(SPEC_07, /^\| `silence` \|.* a sample beyond ±(\d+), which is 1\/128 of full scale/gm);
  assert.deepEqual(all(APP, /^const MIC_PEAK = (\d+);/gm), [level]);
  assert.equal(Number(level), 32768 / 128);
  // The meters mark that level as the lower edge of a good one, in dB of full scale.
  assert.deepEqual(all(PAGE, /<meter [^>]*low="(-?\d+)"/g).map(Number), Array(2).fill(Math.round(20 * Math.log10(1 / 128))));
});

test("every outcome of the microphone check has its text", () => {
  const told = all(APP, /\btell\("([^"]+)"\)/g);
  const failed = [...all(APP, /Error: "([^"]+)"/g), ...all(APP, /\btell\(outcomes\[error\.name\] \?\? "([^"]+)"\)/g)];
  const outcomes = [...told, ...failed].sort();
  assert.deepEqual(outcomes, ["denied", "failed", "heard", "missing", "quiet", "speak", "unsupported"]);
  assert.deepEqual(all(PAGE, /data-mic="([^"]+)"/g).sort(), outcomes);
});

test("the choice of the head comes before the start button, off, and only the script shows it", () => {
  const available = section("available");
  const choice = available.indexOf('<div id="choice" hidden>');
  assert.ok(choice > 0 && choice < available.indexOf('id="start"'));
  assert.match(available, /<input type="checkbox" id="head" autocomplete="off" \/>/); // not `checked`: app.js sets it
  // The owner's label alone, with no description. Under it, hidden until the script shows them: the choice while the
  // server builds its head, whose first line is the owner's (2026-12-10) and the rest the lead's drafts, by phase;
  // and the owner's line for a conversation that asked for the head before it was built.
  const box = available.slice(choice).split('<p><button type="button" id="start"')[0];
  const owners = "じっくり答えるモードは準備中です（あと約{head}秒、最大{head_wait}分）。ここで待つか、今回は通常モードで始めて、続けてもう1回話すときに使ってください。";
  const race = "じっくり答えるモードは準備中のため、この会話では使えません";
  const texts = all(words(box).replace(/<span id="[^"]+"><\/span>/g, "{}"), />\s*([^<>]*\S)\s*</g);
  assert.deepEqual(texts, [
    ...["じっくり答えるモード（試験中）", owners, "準備中です（あと約{}秒、最大{}秒）。", "準備ができました。"],
    ...["準備が間に合いませんでした。", "待つ", "じっくり答えるモードで始める", "通常モードで始める", "残り {} 秒", race],
  ]);
  assert.ok(box.includes('<div id="window" hidden>') && box.includes(`<p id="building" hidden>${race}</p>`));
  // A phase that comes within the state `ready` is read out once: `press` and `late` are in a live region, and the
  // seconds that every answer changes are not.
  const [, live] = box.match(/<div role="status">([^]*?)<\/div>/);
  assert.deepEqual(all(live, /data-phase="([^"]+)"/g), ["press", "late"]);
  assert.match(APP, /^const HEAD_ON = false;$/m); // off until M7-D5 decides
});

test("before the start button, the owner's line of usage, then the link to the blog post, empty until it has an address", () => {
  const [top] = PAGE.split('<section data-state="available"');
  const usage = "ヘッドホンをお使いください（スピーカーだと自分の声を拾って止まることがあります）";
  assert.ok(top.includes(`<p>${usage}</p>`)); // the owner's words, character for character
  assert.ok(top.includes('<a id="blog" hidden></a>')); // no text and no address yet: the owner gives both
  assert.match(APP, /^const BLOG = "";$/m);
});

test("the text for visitors is Japanese and all of it is in index.html: the scripts are ASCII", () => {
  assert.match(PAGE, /<html lang="ja">/);
  for (const [name, text] of Object.entries(FILES)) {
    if (name !== "index.html") absent(name, text, /[^\x00-\x7f]/);
  }
});

test("before the box of consent, the page says that the start button loads Turnstile and contacts Cloudflare", () => {
  const [terms] = section("available").split('id="consent"');
  assert.match(terms, /<li>[^<]*会話を始める[^<]*Cloudflare 社の Turnstile[^<]*Cloudflare 社のサーバーと通信[^<]*<\/li>/);
  // Below every state, and below the line of the owner's contact.
  assert.match(PAGE, /<\/section>\s*<!--[^>]*-->\s*<p id="contact" hidden>[^]*?<\/p>\s*<!--[^>]*-->\s*<div id="bot" hidden><\/div>\s*<\/main>/);
});

test("no file of the site reaches anything but the server and the bot check, and none keeps or records audio", () => {
  for (const [name, text] of Object.entries(FILES)) {
    const addresses = all(text, /((?:https?:|wss?:)[^"'`\s]*|\/\/[a-z0-9.-]+\.[a-z]{2,})/gi);
    assert.deepEqual(addresses, name === "app.js" ? [SERVER, WIDGET] : [], name);
    // One script on the page, app.js, and one that app.js adds when it needs a token: that of the bot check, the
    // one file that is not of the site.
    const scripts = { "index.html": ["<script"], "app.js": ['createElement("script")'] };
    assert.deepEqual(all(text, /(createElement\("script"\)|<script\b)/g), scripts[name] ?? [], name);
    absent(name, text, /@import|\burl\(|importScripts|\beval\b/); // other ways to load something
    absent(name, text, /MediaRecorder|localStorage|sessionStorage|indexedDB|\bcaches\b|cookie/); // ways to keep
    absent(name, text, /XMLHttpRequest|EventSource|RTCPeerConnection|sendBeacon/); // other ways to send
    // The page talks to admission and to the relay, from app.js only.
    assert.equal(all(text, /(\bfetch\()/g).length, name === "app.js" ? 1 : 0, name);
    assert.equal(all(text, /(new WebSocket\()/g).length, name === "app.js" ? 1 : 0, name);
  }
  assert.deepEqual(all(PAGE, /<script[^>]*src="([^"]+)"/g), ["app.js"]);
  assert.deepEqual(all(PAGE, /(<link[^>]*>)/g), ['<link rel="icon" href="data:," />']); // no request for an icon
  assert.deepEqual(all(PAGE, /<(img|iframe|audio|video|form|object|embed)\b/g), []);
  assert.deepEqual(all(APP, /addModule\("([^"]+)"\)/g), ["capture-worklet.js", "playout-worklet.js"]);
  assert.match(APP, new RegExp(`^const SERVER = "${SERVER}";$`, "m"));
  assert.match(APP, /^const SITE_KEY = "";$/m); // no widget, until the owner has made one for the host of the page
  assert.match(APP, new RegExp(`^const TURNSTILE = "${WIDGET.replace("?", "\\?")}";$`, "m"));
  assert.deepEqual(all(APP, /\.src = ([^;]+);/g), ["TURNSTILE"]);
  assert.deepEqual(all(APP, /\$\{SERVER[^}]*\}(\/[a-z/]+)/g), ["/api/session", "/ws"]);
});
