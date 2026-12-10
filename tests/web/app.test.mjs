/** Tests of web/site/app.js that need no browser: the script runs in Node against stand-ins for the page, the
 * microphone, the AudioContext, admission and the relay, and the stand-ins record all that leaves the device. Every
 * test loads the script anew, as a visit does. The messages of the relay are those of the vectors that the relay is
 * tested with. The widget of the bot check is a stand-in too: the tests of a page with a site key run a copy of
 * web/ in the temporary directory whose app.js has the key. */

import assert from "node:assert/strict";
import { cpSync, mkdtempSync, readFileSync, rmSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import test, { after } from "node:test";
import { pathToFileURL } from "node:url";

import { AGENT, END, hello, packAudio, unpackAudio } from "../../web/site/protocol.js";

const PAGE = readFileSync(new URL("../../web/site/index.html", import.meta.url), "utf8");
const VECTORS = JSON.parse(readFileSync(new URL("../serve/protocol_vectors.json", import.meta.url), "utf8"));
const [READY, TOKEN, CLOSED] = VECTORS.server_control;
const API = "http://127.0.0.1:8001/api/session";
const WIDGET = "https://challenges.cloudflare.com/turnstile/v0/api.js?render=explicit";
const NONE = new TypeError("Failed to fetch"); // what `fetch` gives the page when no answer came that it may read
let visits = 0;

const SITE = new URL("../../web/site/app.js", import.meta.url);
const SITE_KEY = "1x00000000000000000000AA"; // the test key of Turnstile; no test loads anything from anywhere
const copy = mkdtempSync(join(tmpdir(), "saplex-web-"));
after(() => rmSync(copy, { recursive: true }));
cpSync(new URL("../../web/", import.meta.url), copy, { recursive: true });
const [before, ...rest] = readFileSync(SITE, "utf8").split('const SITE_KEY = "";\n');
assert.equal(rest.length, 1); // app.js as it is has no site key
writeFileSync(join(copy, "site/app.js"), `${before}const SITE_KEY = "${SITE_KEY}";\n${rest[0]}`);
const KEYED = pathToFileURL(join(copy, "site/app.js")); // the page of a deployment whose bot check is Turnstile
const [plain, ...others] = readFileSync(SITE, "utf8").split("const HEAD = false;\n");
assert.equal(others.length, 1); // app.js as it is offers no head
writeFileSync(join(copy, "site/headed.js"), `${plain}const HEAD = true;\n${others[0]}`);
const HEADED = pathToFileURL(join(copy, "site/headed.js")); // the page of a deployment that offers the head
/** A copy of app.js named `name` in which every line `const X = ...;` of `settings` is set as given. */
function variant(name, settings) {
  let text = readFileSync(SITE, "utf8");
  for (const [line, set] of settings) {
    assert.equal(text.split(`${line}\n`).length, 2, line); // app.js has the line once
    text = text.replace(`${line}\n`, `${set}\n`);
  }
  writeFileSync(join(copy, `site/${name}`), text);
  return pathToFileURL(join(copy, `site/${name}`));
}
const HEAD_ON = variant("head-on.js", [["const HEAD = false;", "const HEAD = true;"], ["const HEAD_ON = false;", "const HEAD_ON = true;"]]);
const BLOG = "https://blog.example/saplex-ja"; // a stand-in for the owner's post
const BLOGGED = variant("blogged.js", [['const BLOG = "";', `const BLOG = "${BLOG}";`]]);
// The owner's contact, joined here as app.js joins its parts: no file holds the address whole.
const [, NAME, HOST, ENDING] = readFileSync(SITE, "utf8").match(/^const CONTACT = \["(\w+)", "(\w+)", "(\w+)"\];$/m);
const ADDRESS = `${NAME}@${HOST}.${ENDING}`;
const CONTACT = [false, `mailto:${ADDRESS}`, ADDRESS]; // what `contact` gives while the page shows the contact
const NOON = Date.UTC(2026, 11, 10, 15, 30); // the clock of the tests of the day's turn: 15:30 UTC on 10 December

/** An element of the page, as far as app.js looks at one. */
const element = (dataset, more) => ({
  dataset,
  hidden: false,
  disabled: false,
  textContent: "",
  children: [],
  append(child) {
    this.children.push(child);
  },
  focus() {},
  removeAttribute(name) {
    delete this[name];
  },
  ...more,
});

/** The elements that `html` marks with the data attribute `name`, hidden where the page has them hidden at first. */
const marked = (html, name) =>
  [...html.matchAll(new RegExp(`data-${name}="([^"]+)"( hidden)?`, "g"))].map(([, value, hidden]) =>
    element({ [name]: value }, { hidden: Boolean(hidden) }),
  );

/** A browser that has loaded the page `app`. `answers` are those of admission, in order: NONE for a request without
 * an answer, a SyntaxError for an answer that is not JSON, a promise for an answer that comes when the test says.
 * `microphone` is getUserMedia. A test that sets `world.deviceRateOnly` has a browser without a context at 24 kHz.
 * `texts` are the texts that the page has in its elements, by id. */
async function visit(t, answers, microphone, app = SITE, search = "", texts = {}) {
  globalThis.location = { search }; // of the address of the page
  const world = { now: 0, requests: [], sockets: [], micStopped: false, contextClosed: false, nodes: {}, sources: [] };
  Object.assign(world, { contexts: [], meters: [element({}, { min: -60 }), element({}, { min: -60 })] });
  Object.assign(world, { wired: [], played: [] }); // worklets connected to something, audio handed to the playout
  Object.assign(world, { listeners: {}, kept: [] }); // of events of the window; `keepalive` of every request
  Object.assign(world, { scripts: [], head: [], resets: [] }); // script elements made and added, widgets reset
  delete globalThis.turnstile; // it comes with the script of the widget
  t.mock.method(performance, "now", () => world.now);
  const ids = {};
  const has = (id, attribute) => PAGE.includes(`id="${id}" ${attribute}`);
  const first = (id) => ({ hidden: has(id, "hidden"), disabled: has(id, "disabled"), textContent: texts[id] ?? "" });
  world.$ = (id) => (ids[id] ??= element({}, first(id)));
  world.sections = PAGE.split("<section ")
    .slice(1)
    .map((html) => {
      const reasons = marked(html.split("</section>")[0], "reason");
      const heading = element({});
      const inside = { reasons, querySelectorAll: () => reasons, querySelector: () => heading };
      return Object.assign(marked(html, "state")[0], inside);
    });
  // The states whose section has a button: the choice of the head goes above it (`world.choiceIn`).
  world.buttoned = PAGE.split("<section ")
    .slice(1)
    .filter((html) => /id="start"|data-leave="/.test(html.split("</section>")[0]))
    .map((html) => marked(html, "state")[0].dataset.state);
  world.told = marked(PAGE, "mic");
  world.buttons = marked(PAGE, "leave");
  world.fills = marked(PAGE, "fill"); // where a text names a number
  // The paragraphs and buttons of the choice of the head by phase (one with an id is the element that `$` gives),
  // and the paragraphs of the estimate of a wait.
  world.phases = [...PAGE.matchAll(/<(\w+)[^>]*?(?: id="([^"]+)")? data-phase="([^"]+)"/g)].map(([, tag, id, phase]) =>
    Object.assign(id ? world.$(id) : element({}), { tag, id, dataset: { phase } }),
  );
  world.$("window").querySelectorAll = () => world.phases;
  world.estimates = [...PAGE.matchAll(/<p data-estimate hidden>/g)].map(() => {
    const span = element({});
    return element({}, { hidden: true, span, querySelector: () => span });
  });
  const lists = {
    meter: world.meters,
    "[data-fill]": world.fills,
    "[data-estimate]": world.estimates,
    "[data-state]": world.sections,
    "[data-mic]": world.told,
    "[data-leave]": world.buttons,
  };
  globalThis.document = {
    title: "site",
    getElementById: world.$,
    querySelectorAll: (selector) => lists[selector],
    querySelector(selector) {
      const [, state] = selector.match(/^\[data-state="(\w+)"\] :is\(#start, \[data-leave\]\)$/);
      return world.buttoned.includes(state) ? { parentElement: { before: () => (world.choiceIn = state) } } : null;
    },
    createElement(tag) {
      const made = element({});
      if (tag === "script") world.scripts.push(made);
      return made;
    },
    head: { append: (child) => world.head.push(child) },
  };
  globalThis.addEventListener = (type, listener) => (world.listeners[type] = listener);
  world.track = { stop: () => (world.micStopped = true) };
  microphone ??= async (constraints) => {
    world.constraints = constraints;
    return { getTracks: () => [world.track] };
  };
  const mediaDevices = { getUserMedia: microphone };
  Object.defineProperty(globalThis, "navigator", { configurable: true, value: { mediaDevices } });
  globalThis.AudioContext = class {
    state = "running";
    destination = "loudspeaker";
    sampleRate = 24000;
    baseLatency = 0.005; // seconds, as a browser reports them
    outputLatency = 0.024;
    audioWorklet = {
      addModule: async () => {
        if (world.noWorklets) throw new DOMException("the module did not load", "AbortError");
      },
    };
    constructor(options) {
      world.contexts.push(options);
      if (options && world.deviceRateOnly) throw new DOMException("no such rate", "NotSupportedError");
      world.context = this;
    }
    createMediaStreamSource = (stream) => {
      const source = { stream, to: [], connect: (node) => source.to.push(node.name), disconnect: () => (source.to = []) };
      world.sources.push(source);
      return source;
    };
    close() {
      world.contextClosed = true;
    }
  };
  globalThis.AudioWorkletNode = class {
    port = { postMessage: (message) => world.played.push(message) };
    constructor(context, name, options) {
      Object.assign(this, { name, options });
      world.nodes[name] = this;
      if (name === "capture") world.mic = (peak) => this.port.onmessage?.({ data: pcm(peak) }); // as a port does
    }
    connect(to) {
      world.wired.push([this.name, to]);
    }
  };
  globalThis.WebSocket = class {
    static CONNECTING = 0;
    static OPEN = 1;
    static CLOSED = 3;
    readyState = WebSocket.CONNECTING;
    sent = [];
    constructor(url) {
      this.url = url;
      world.sockets.push(this);
    }
    send(data) {
      this.sent.push(data);
    }
    close() {
      this.readyState = WebSocket.CLOSED;
    }
  };
  globalThis.fetch = async (url, { method, body, keepalive }) => {
    world.requests.push([method, url, body]);
    world.kept.push(keepalive);
    const answer = await answers.shift();
    if (answer === NONE) throw answer;
    return {
      async json() {
        if (answer instanceof SyntaxError) throw answer;
        return answer;
      },
    };
  };
  await import(`${app}?visit=${(visits += 1)}`);
  return world;
}

/** The script of the widget has loaded: Turnstile is there and the page renders its widget. Returns what the page
 * asked `turnstile.render` for. */
function load(world) {
  globalThis.turnstile = {
    render(container, options) {
      world.widget = { container, options };
      return "w1";
    },
    reset: (widget) => world.resets.push(widget),
  };
  world.head[0].onload();
  return world.widget;
}

/** The waits of the page between two requests, as [ms, the function that ends the wait], instead of the clock. */
function timers(t) {
  const waits = [];
  t.mock.method(globalThis, "setTimeout", (resume, ms) => waits.push([ms, resume]));
  return waits;
}

/** Let the page run until it waits for the clock, the widget or the visitor. */
const settle = () => new Promise((resolve) => setImmediate(resolve));

/** The bodies of the POSTs that the page has sent. */
const posts = (world) => world.requests.filter(([method]) => method === "POST").map(([, , body]) => JSON.parse(body));

/** A mic packet of the capture worklet with one sample at `peak`. */
const pcm = (peak) => Int16Array.from({ length: 480 }, (_, i) => (i === 7 ? peak : i % 5));

/** The state that the page shows, and the reason whose text it shows there. */
function shown(world) {
  const [section, ...others] = world.sections.filter((section) => !section.hidden);
  assert.deepEqual(others, []);
  return [section.dataset.state, ...section.reasons.filter((p) => !p.hidden).map((p) => p.dataset.reason)];
}

/** What the page shows of the choice of the head: null, or the phase of the paragraph that shows, the buttons that
 * show (a minus before one that is disabled), and the countdown if it shows. */
function choice(world) {
  const { $ } = world;
  if ($("choice").hidden || $("window").hidden) return null;
  const shows = world.phases.filter((element) => !element.hidden);
  const buttons = shows.filter(({ tag }) => tag === "button").map(({ id, disabled }) => (disabled ? `-${id}` : id));
  const lines = shows.filter(({ tag }) => tag === "p").map(({ dataset }) => dataset.phase);
  return [...lines, ...buttons, ...($("countdown").hidden ? [] : [`${$("left").textContent} s`])];
}

/** The estimates of a wait that the queue and the start show: whether each is hidden, and its seconds. */
const estimates = (world) => world.estimates.map(({ hidden, span }) => [hidden, span.textContent]);

/** What the microphone check tells the visitor. */
const told = (world) => world.told.filter((p) => !p.hidden).map((p) => p.dataset.mic);

/** The line of the owner's contact: whether it is hidden, and the address and the text of its link. */
const contact = (world) => [world.$("contact").hidden, world.$("mail").href, world.$("mail").textContent];
const NO_CONTACT = [true, undefined, ""];

/** What the page has written where its texts name `name`, in the order of the page. */
const filled = (world, name) => world.fills.filter((span) => span.dataset.fill === name).map((span) => span.textContent);

/** The limits as the texts of the page name them: the length of a session with its unit, the silence in the notice
 * and in the text of the reason `silence`, and the sessions of a visitor a day. */
const limits = (world) => [
  ...filled(world, "session"),
  ...["minutes", "seconds"].filter((id) => !world.$(id).hidden),
  ...filled(world, "silence_s"),
  ...filled(world, "visitor_sessions"),
];

/** The microphone hears `packets` mic packets with the peak `peak`: 25 are the 0.5 s of speech of the check. */
function voice(world, packets = 25, peak = 3000) {
  for (let k = 0; k < packets; k += 1) world.mic(peak);
}

/** The microphone check hears a voice and the visitor presses start. Resolves when admission needs no more asking. */
async function start(world) {
  await world.$("check").onclick();
  voice(world);
  await world.$("start").onclick();
}

/** The visitor presses the cancel button of a wait. */
const cancel = (world) => world.buttons.find((button) => button.dataset.leave === "cancelled").onclick();

/** The relay accepts the connection of the page; with `ready`, it also says that the session has begun. */
function open(world, ready) {
  const [socket] = world.sockets;
  socket.readyState = WebSocket.OPEN;
  socket.onopen();
  if (ready) socket.onmessage({ data: JSON.stringify(ready) });
  return socket;
}

/** The mic packets among what the page has sent to the relay, as [kind, seq, first_sample]. */
const packets = (socket) =>
  socket.sent
    .filter((data) => typeof data !== "string")
    .map(unpackAudio)
    .map(({ kind, seq, firstSample }) => [kind, seq, firstSample]);

test("nothing leaves the device before consent, a voice and start; then mic packets from `ready` to End", async (t) => {
  const world = await visit(t, [{ id: "s1", state: "ready", ticket: "T" }]);
  const { $ } = world;
  assert.deepEqual([$("check").disabled, $("start").disabled, shown(world)], [true, true, ["available"]]);
  assert.equal($("choice").hidden, true); // the server offers no head: the page shows no choice
  for (const checked of [true, false, true]) {
    $("consent").checked = checked;
    $("consent").onchange();
    assert.equal($("check").disabled, !checked); // consent can be taken back
  }
  await $("check").onclick();
  assert.deepEqual([told(world), $("mic").hidden], [["speak"], false]);
  const microphone = { audio: { echoCancellation: true, noiseSuppression: true, autoGainControl: true } };
  assert.deepEqual([world.constraints, world.contexts], [microphone, [{ sampleRate: 24000 }]]);
  world.mic(4); // below the meters
  assert.deepEqual(world.meters.map((meter) => meter.value), [-60, -60]);
  voice(world, 30, 256); // not beyond the level that the relay takes for speech
  assert.deepEqual(world.meters.map((meter) => Math.round(meter.value)), [-42, -42]); // dB of full scale
  assert.equal($("start").disabled, true);
  voice(world, 24, -257); // a quiet voice, but not yet for half a second
  assert.deepEqual([told(world), $("start").disabled], [["speak"], true]);
  world.mic(257);
  assert.deepEqual([told(world), $("start").disabled], [["heard"], false]);
  assert.deepEqual([world.requests, world.sockets], [[], []]);

  await $("start").onclick();
  assert.equal(world.requests.length, 1);
  const [method, url, body] = world.requests[0];
  assert.deepEqual([method, url, Object.keys(JSON.parse(body))], ["POST", API, ["key", "bot"]]);
  assert.equal(JSON.parse(body).bot, ""); // app.js has no site key: no bot check
  assert.equal(world.sockets[0].url, "ws://127.0.0.1:8001/ws");
  const socket = open(world);
  world.mic(2000); // before `ready`: not sent
  assert.deepEqual([socket.sent, shown(world)], [[hello("T")], ["starting"]]);
  assert.equal(JSON.parse(socket.sent[0]).head, false);

  socket.onmessage({ data: JSON.stringify(READY) });
  assert.deepEqual(shown(world), ["conversation"]);
  assert.deepEqual([$("engine").textContent, $("revision").textContent], [READY.engine, READY.revision]);
  for (const peak of [100, 101, 102]) world.mic(peak);
  assert.deepEqual([$("remaining").textContent, $("warning").hidden], ["3:00", true]); // 179.5 s, rounded up
  assert.deepEqual(packets(socket), [[1, 0, 0], [1, 1, 480], [1, 2, 960]]);
  assert.deepEqual(unpackAudio(socket.sent[2]).pcm, pcm(101));
  socket.onmessage({ data: JSON.stringify(TOKEN) });
  socket.onmessage({ data: JSON.stringify({ ...TOKEN, frame: 8, kind: "pend", text: "<|pend|>" }) }); // not said
  assert.deepEqual([$("transcript").children, $("tokens").hidden], [[TOKEN.text], false]);
  const cells = $("strip").children.map((cell) => [cell.dataset.kind, cell.textContent]);
  assert.deepEqual(cells, [["content", TOKEN.text], ["pend", "<|pend|>"]]);

  world.buttons.find((button) => button.dataset.leave === "end").onclick();
  assert.equal(socket.sent.at(-1), END);
  assert.deepEqual([world.micStopped, world.contextClosed, shown(world)], [true, true, ["ended", "end"]]);
  world.mic(2000); // a packet that was on its way
  assert.equal(socket.sent.length, 5);
  assert.equal(world.requests.length, 1); // the session had begun: admission is not told
  assert.deepEqual([world.scripts, world.head], [[], []]); // without a site key the page loads no widget
  // No measurement mode: the playout worklet hears no microphone and tells nothing, and the page shows no numbers.
  const options = { numberOfInputs: 0, outputChannelCount: [1], processorOptions: { measure: false } };
  assert.deepEqual([world.nodes.playout.options, world.sources.map((source) => source.to)], [options, [["capture"]]]);
  assert.deepEqual([world.nodes.playout.port.onmessage, $("measured").hidden], [undefined, true]);
});

test("where the server offers the head, the visitor chooses it before the conversation, once for all of it", async (t) => {
  for (const chosen of [false, true]) {
    const world = await visit(t, [{ id: "s1", state: "ready", ticket: "T" }], undefined, HEADED);
    const { $ } = world;
    assert.deepEqual([$("choice").hidden, $("head").disabled, $("building").hidden], [false, false, true]);
    $("head").checked = chosen;
    await start(world);
    assert.equal($("head").disabled, true); // from the connection on, the choice is fixed
    const socket = open(world, READY);
    assert.deepEqual([world.choiceIn, $("choice").hidden, $("building").hidden], ["conversation", false, true]);
    $("head").checked = !chosen; // in mid-conversation: nothing is said of it
    world.mic(2000);
    world.buttons.find((button) => button.dataset.leave === "end").onclick();
    assert.deepEqual(socket.sent.filter((data) => typeof data === "string"), [hello("T", chosen), END]);
    assert.deepEqual([shown(world), $("choice").hidden], [["ended", "end"], true]); // no choice once it is over
  }
});

const BUILDS = { id: "s2", building: true }; // a session while the server builds its head
const WAITS = { ...BUILDS, state: "ready", ticket: "T", phase: "wait", left: 60, estimate: 32 };

test("a visitor who wants the head while it is built waits for it and starts with it once it is", async (t) => {
  const waits = timers(t);
  const world = await visit(
    t,
    [
      { ...BUILDS, state: "starting", estimate: 128 },
      { ...BUILDS, state: "starting", estimate: 126 }, // to the GET of the button
      WAITS,
      { id: "s2", state: "ready", ticket: "T2", phase: "press", left: 15 },
    ],
    undefined,
    HEADED,
  );
  const { $ } = world;
  $("head").checked = true;
  const started = start(world);
  await settle();
  // While the engine starts: its estimate, the owner's line and the two buttons, and no countdown (no extra GPU).
  assert.deepEqual([shown(world), world.choiceIn, choice(world)], [["starting"], "starting", ["choose", "wait", "without"]]);
  assert.deepEqual(estimates(world), [[false, 128], [false, 128]]);
  $("wait").onclick();
  await settle();
  assert.deepEqual([world.requests.at(-1), choice(world)], [["GET", `${API}/s2?wait`, undefined], ["choose", "-wait", "without"]]);
  waits.at(-1)[1](); // every request from now on says that the visitor waits
  await settle();
  // The engine is ready, its head is not: the estimate of the head and the most to wait, as the server says them.
  assert.deepEqual([shown(world), world.choiceIn, choice(world)], [["ready"], "ready", ["wait", "-with", "without"]]);
  assert.deepEqual([$("head-estimate").textContent, $("head-left").textContent], [32, 60]);
  waits.at(-1)[1]();
  await settle();
  assert.deepEqual(choice(world), ["press", "with", "without", "15 s"]);
  $("with").onclick();
  await started;
  assert.deepEqual(world.requests.map(([method, url]) => `${method} ${url.slice(API.length)}`), [
    ...["POST ", "GET /s2?wait", "GET /s2?wait", "GET /s2?wait"],
  ]);
  const socket = open(world, READY);
  assert.deepEqual([socket.sent, $("head").disabled, choice(world)], [[hello("T2", true)], true, null]);
});

test("a visitor whose 60 s for the head run out has 15 s to start without it, and one who does not wait starts at once", async (t) => {
  const waits = timers(t);
  const choosing = { ...BUILDS, state: "ready", ticket: "T", phase: "choose", left: 20 };
  const late = { ...BUILDS, state: "ready", ticket: "T3", phase: "late", left: 15 };
  let world = await visit(t, [choosing, WAITS, late], undefined, HEADED);
  world.$("head").checked = true;
  let started = start(world);
  await settle();
  assert.deepEqual([shown(world), choice(world)], [["ready"], ["choose", "wait", "without", "20 s"]]);
  world.$("wait").onclick();
  await settle();
  waits.at(-1)[1]();
  await settle();
  assert.deepEqual(choice(world), ["late", "without", "15 s"]);
  world.$("without").onclick();
  await started;
  assert.deepEqual([open(world, READY).sent, world.$("head").checked], [[hello("T3", false)], false]);

  world = await visit(t, [choosing], undefined, HEADED);
  world.$("head").checked = true;
  started = start(world);
  await settle();
  world.$("without").onclick(); // the switch goes off: the visitor starts as one who never wanted the head
  await started;
  assert.deepEqual([open(world, READY).sent, world.$("head").checked, world.requests.length], [[hello("T", false)], false, 1]);
});

test("a visitor who wants the head is offered the choice in the queue while it is built, and may wait from there", async (t) => {
  const waits = timers(t);
  const world = await visit(t, [{ ...BUILDS, state: "queued", position: 1, estimate: 60 }, {}, WAITS], undefined, HEADED);
  const { $ } = world;
  $("head").checked = true;
  const started = start(world);
  await settle();
  assert.deepEqual([shown(world), world.choiceIn, choice(world)], [["queued"], "queued", ["choose", "wait", "without"]]);
  $("wait").onclick(); // admission learns it at once: its first `ready` answer is in `wait`
  await settle();
  waits.at(-1)[1]();
  await settle();
  assert.deepEqual([shown(world), choice(world)], [["ready"], ["wait", "-with", "without"]]);
  $("without").onclick();
  await started;
  assert.deepEqual(world.requests.map(([method, url]) => `${method} ${url.slice(API.length)}`), [
    ...["POST ", "GET /s2?wait", "GET /s2?wait"],
  ]);
  assert.deepEqual(open(world, READY).sent, [hello("T", false)]);
});

test("the switch moves no request: no POST while the gateway does not answer, and the GET every 2 s in the queue", async (t) => {
  const waits = timers(t);
  const queued = { ...BUILDS, state: "queued", position: 1, estimate: 60 };
  const world = await visit(t, [NONE, queued, queued, { id: "s2", state: "ready", ticket: "T" }], undefined, HEADED);
  const { $ } = world;
  const flip = async () => {
    for (const checked of [true, false, true, false]) {
      $("head").checked = checked;
      $("head").onchange();
      await settle();
    }
  };
  const started = start(world);
  await settle();
  await flip();
  assert.deepEqual([shown(world), world.requests.length, waits.length], [["starting"], 1, 1]);
  waits[0][1]();
  await settle();
  await flip();
  assert.deepEqual([shown(world), world.requests.length, waits.length], [["queued"], 2, 2]);
  waits[1][1]();
  await settle();
  waits[2][1]();
  await started;
  assert.deepEqual([world.requests.map(([method]) => method), waits.map(([ms]) => ms)], [
    ["POST", "POST", "GET", "GET"],
    [2000, 2000, 2000],
  ]);
  assert.deepEqual(open(world).sent, [hello("T", false)]);
});

test("a countdown that runs out ends the wait as expired, with the owner's contact, from every phase", async (t) => {
  for (const phase of ["choose", "wait", "press", "late"]) {
    const waits = timers(t);
    const world = await visit(t, [{ ...BUILDS, state: "ready", ticket: "T", phase, left: 1 }, { id: "s2", state: "ended" }], undefined, HEADED);
    world.$("head").checked = true;
    const started = start(world);
    await settle();
    waits.at(-1)[1]();
    await started;
    assert.deepEqual([shown(world), contact(world), world.sockets], [["ended", "expired"], CONTACT, []], phase);
    // Past the waits of the day (the owner, 2026-12-10), the visitor who tries again (the page anew) is refused as
    // when the sessions of the day are used up: that screen, with the contact, and no other text.
    const again = await visit(t, [{ reason: "quota" }], undefined, HEADED);
    await start(again);
    assert.deepEqual([shown(again), contact(again)], [["closed", "quota"], CONTACT], phase);
  }
});

test("a visitor who closes the tab while the head is built gives the slot up at once, in every phase", async (t) => {
  for (const phase of ["choose", "wait", "press", "late"]) {
    timers(t);
    const world = await visit(t, [{ ...BUILDS, state: "ready", ticket: "T", phase, left: 9 }, {}], undefined, HEADED);
    world.$("head").checked = true;
    start(world);
    await settle();
    world.listeners.pagehide();
    assert.deepEqual([world.requests.at(-1), world.kept.at(-1)], [["DELETE", `${API}/s2`, undefined], true], phase);
    assert.deepEqual([shown(world), world.sockets], [["ended", "cancelled"], []]);
  }
});

test("a page that offers no head shows nothing of its choice and connects at once, whatever the server says", async (t) => {
  const waits = timers(t);
  const world = await visit(t, [{ ...BUILDS, state: "starting", estimate: 128 }, { ...BUILDS, state: "ready", ticket: "T", phase: "choose", left: 20 }]);
  const started = start(world);
  await settle();
  assert.deepEqual([shown(world), choice(world), estimates(world)], [["starting"], null, [[false, 128], [false, 128]]]);
  waits.at(-1)[1]();
  await started;
  assert.deepEqual([open(world, READY).sent, world.$("choice").hidden], [[hello("T")], true]);
});

test("a conversation that asked for the head before it was built runs without it, and the page says so", async (t) => {
  // Admission said the head was built: the page asks for it. The relay says that it was not (a race).
  const world = await visit(t, [{ id: "s3", state: "ready", ticket: "T" }], undefined, HEAD_ON);
  const { $ } = world;
  await start(world);
  const socket = open(world, { ...READY, building: true });
  assert.deepEqual([shown(world), world.choiceIn, $("choice").hidden], [["conversation"], "conversation", false]);
  assert.deepEqual([$("head").checked, $("head").disabled, $("building").hidden], [false, true, false]);
  assert.deepEqual(socket.sent, [hello("T", true)]);
  world.mic(2000);
  assert.deepEqual(packets(socket), [[1, 0, 0]]); // the conversation runs
  // A page that offers no head shows none of it, whatever the server says.
  const plain = await visit(t, [{ id: "s3", state: "ready", ticket: "T" }]);
  await start(plain);
  const said = open(plain, { ...READY, building: true });
  assert.deepEqual([plain.$("choice").hidden, said.sent, shown(plain)], [true, [hello("T")], ["conversation"]]);
});

test("the switch starts as HEAD_ON says, off in the repository, and the visitor may change it", async (t) => {
  for (const [app, on] of [[HEADED, false], [HEAD_ON, true]]) {
    const world = await visit(t, [{ id: "s1", state: "ready", ticket: "T" }], undefined, app);
    assert.equal(world.$("head").checked, on);
    await start(world);
    assert.deepEqual(open(world, READY).sent, [hello("T", on)]); // the visitor has not touched it
  }
  const world = await visit(t, [], undefined, SITE);
  assert.equal(world.$("head").checked, false); // HEAD_ON of app.js as it is
});

test("the link to the blog post shows only once it has both an address and a text", async (t) => {
  const named = { blog: "the post" }; // a stand-in for the text that the owner writes in index.html
  const plain = await visit(t, [], undefined, SITE, "", named);
  assert.equal(plain.$("blog").hidden, true); // app.js as it is has no address: nothing is shown
  for (const texts of [{}, { blog: " \n " }]) {
    const nameless = await visit(t, [], undefined, BLOGGED, "", texts);
    assert.equal(nameless.$("blog").hidden, true, JSON.stringify(texts)); // no link that has nothing to read
  }
  const blogged = await visit(t, [], undefined, BLOGGED, "", named);
  assert.deepEqual([blogged.$("blog").hidden, blogged.$("blog").href], [false, BLOG]);
});

test("with ?measure the page finds the delay of the device, then shows the latencies of the session; it sends none", async (t) => {
  const waits = timers(t);
  const opened = []; // every microphone that the page has asked for: what it asked for, and the track
  const microphone = async ({ audio }) => {
    const track = { stop: () => (track.stopped = true), getSettings: () => ({ latency: 0.01 }) };
    opened.push({ audio, track });
    return { getTracks: () => [track] };
  };
  const world = await visit(t, [{ id: "s20", state: "ready", ticket: "T" }], microphone, SITE, "?measure");
  const { $ } = world;
  const checked = $("check").onclick();
  await settle();
  const { playout } = world.nodes;
  const tells = (...lines) => lines.forEach((line) => playout.port.onmessage?.({ data: line })); // as a port does
  assert.deepEqual(playout.options, { numberOfInputs: 1, outputChannelCount: [1], processorOptions: { measure: true } });
  // The calibration: five bursts a second apart, heard by a microphone without echo cancellation. Each one leaves
  // the worklet 1280 frames after it was handed over and is back 1536 frames (64 ms) later.
  const raw = { echoCancellation: false, noiseSuppression: false, autoGainControl: false };
  assert.deepEqual([opened.length, opened[1].audio, world.sources[1].to], [2, raw, ["playout"]]);
  for (let burst = 0; burst < 5; burst += 1) {
    assert.deepEqual([world.played.length, world.played[burst].length, waits.length], [burst + 1, 2400, 1]);
    voice(world); // a sound during the bursts is no part of the check: the page waits for the calibration
    assert.deepEqual([told(world), $("start").disabled], [[], true]);
    const left = 24000 * burst + 1280;
    tells([left - 128, 0, 0], [left, 0, 0.5], [left + 1536, 0.1, 0.5], [left + 2400, 0.1, 0], [left + 4096, 0, 0]);
    const [ms, resume] = waits.shift();
    assert.equal(ms, 1000);
    resume();
    await settle();
  }
  await checked;
  assert.deepEqual([opened[1].track.stopped, opened[0].track.stopped, told(world)], [true, undefined, ["speak"]]);
  assert.deepEqual(world.sources.map((source) => source.to), [["capture", "playout"], []]);
  tells([200000, 0.5, 0.5]); // before `ready`: no part of the session
  voice(world);
  await $("start").onclick();
  const socket = open(world, READY);
  // A visitor's turn of 2 s, answered 1 s later; then the visitor speaks into the answer, which stops 1 s later,
  // and the agent answers 0.5 s after the visitor has ended.
  tells([0, 0, 0], [24000, 0.1, 0], [72000, 0, 0], [96000, 0, 0.5], [144000, 0.1, 0.5], [168000, 0.1, 0]);
  tells([216000, 0, 0], [228000, 0, 0.5], [290000, 0, 0]);
  assert.equal($("measured").hidden, true);
  world.buttons.find((button) => button.dataset.leave === "end").onclick();
  assert.deepEqual([shown(world), $("measured").hidden], [["ended", "end"], false]);
  assert.deepEqual($("measured").textContent.split("\n"), [
    "measurement mode: frames of the AudioContext at 24000 Hz, given in ms",
    "loopback: 5 of 5 bursts heard: 64 64 64 64 64",
    "the browser reports (base, output, microphone): 5 24 10",
    "added to every latency below: 64 (the median loopback)",
    "turns: visitor 2, agent 2; the agent did not stop for 0",
    "response latency (the visitor's turn ends -> the agent's begins): n 2, median 564, p90 1064: 1064 564",
    "stop latency (the visitor begins in the agent's turn -> that turn ends): n 1, median 1064, p90 1064: 1064",
    "path delay at the start (an engine that echoes: the visitor begins -> the agent begins): n 0",
    "path delay at the end (an engine that echoes: the visitor ends -> the agent ends): n 0",
  ]);
  assert.deepEqual([socket.sent, world.requests.length], [[hello("T"), END], 1]); // nothing of it has left the device
});

test("the last 20 s show the warning; the relay's `closed` shows its reason and stops the audio", async (t) => {
  const world = await visit(t, [{ id: "s2", state: "ready", ticket: "T" }]);
  await start(world);
  const socket = open(world, { ...READY, deadline: 21 });
  world.mic(0);
  assert.deepEqual([world.$("remaining").textContent, world.$("warning").hidden], ["0:21", true]);
  world.now = 1000;
  world.mic(0);
  assert.deepEqual([world.$("remaining").textContent, world.$("warning").hidden], ["0:20", false]);
  socket.onmessage({ data: JSON.stringify(CLOSED) });
  assert.deepEqual([world.micStopped, world.contextClosed, shown(world)], [true, true, ["ended", "deadline"]]);
  assert.deepEqual(socket.sent.map((data) => typeof data), ["string", "object", "object"]); // no `end` to the relay
});

test("the page plays every agent packet and shows whether the agent speaks", async (t) => {
  const world = await visit(t, [{ id: "s14", state: "ready", ticket: "T" }]);
  await start(world);
  const socket = open(world, READY);
  const agent = (seq, samples) => packAudio(AGENT, seq, 0, Int16Array.from(samples));
  const says = () => ["listening", "speaking"].filter((id) => !world.$(id).hidden);
  assert.deepEqual([socket.binaryType, world.wired], ["arraybuffer", [["playout", "loudspeaker"]]]);
  assert.deepEqual(says(), ["listening"]);
  socket.onmessage({ data: agent(0, [1, 1024, -1024]) }); // not beyond the level of speech
  assert.deepEqual([world.played, says()], [[Int16Array.of(1, 1024, -1024)], ["listening"]]);
  socket.onmessage({ data: agent(1, [0, -1025]) });
  assert.deepEqual([world.played.length, says()], [2, ["speaking"]]);
  socket.onmessage({ data: agent(2, [5]) });
  assert.deepEqual([world.played.length, says(), shown(world)], [3, ["listening"], ["conversation"]]);
});

test("an AudioContext that stops before `ready` ends the session: no connection, and admission is told", async (t) => {
  const world = await visit(t, [
    { id: "s3", state: "ready", ticket: "T" },
    { id: "s3", state: "ended" },
  ]);
  await start(world);
  world.context.state = "suspended";
  world.context.onstatechange();
  assert.deepEqual([world.micStopped, world.contextClosed, shown(world)], [true, true, ["ended", "suspended"]]);
  assert.deepEqual(world.requests.at(-1), ["DELETE", `${API}/s3`, undefined]);
  assert.deepEqual([world.sockets[0].readyState, world.sockets[0].sent], [WebSocket.CLOSED, []]);
});

test("the check wants half a second of speech within two, and gives a hint after five seconds without it", async (t) => {
  const world = await visit(t, []);
  const { $ } = world;
  await $("check").onclick();
  voice(world, 24); // a click, a cough: 0.48 s
  voice(world, 76, 100);
  voice(world, 1); // the first 24 are more than 2 s ago by now
  assert.deepEqual([told(world), $("start").disabled], [["speak"], true]);
  voice(world, 148, 100);
  assert.deepEqual(told(world), ["speak"]); // 249 packets
  world.mic(100);
  assert.deepEqual([told(world), $("start").disabled], [["quiet"], true]); // the meter has stayed low for 5 s
  voice(world, 24);
  assert.deepEqual([told(world), $("start").disabled], [["quiet"], true]);
  world.mic(3000);
  assert.deepEqual([told(world), $("start").disabled], [["heard"], false]);
});

test("a browser that gives no AudioContext at 24 kHz gets one at the rate of the device", async (t) => {
  const world = await visit(t, []);
  world.deviceRateOnly = true;
  await world.$("check").onclick();
  assert.deepEqual([told(world), world.contexts], [["speak"], [{ sampleRate: 24000 }, undefined]]);
});

for (const [error, outcome] of [
  ["NotAllowedError", "denied"],
  ["NotFoundError", "missing"],
  ["TypeError", "unsupported"],
  ["NotReadableError", "failed"],
]) {
  test(`a microphone that fails with ${error} is told as ${outcome}, and the check can be repeated`, async (t) => {
    const world = await visit(t, [], async () => {
      throw Object.assign(new Error("no microphone"), { name: error });
    });
    await world.$("check").onclick();
    assert.deepEqual([told(world), world.$("check").disabled, world.$("start").disabled], [[outcome], false, true]);
    assert.deepEqual([world.requests, world.sockets], [[], []]);
  });
}

for (const [answer, state] of [
  [{ reason: "full" }, ["closed", "full"]],
  [{ reason: "origin" }, ["closed", "other"]], // a reason without a text of its own
  [{ id: "s4", state: "ended" }, ["ended", "ticket"]], // admission has ended the wait
]) {
  const title = `admission answers ${JSON.stringify(answer)}: the page shows ${state.join(" ")}, with no connection`;
  test(title, async (t) => {
    const world = await visit(t, [answer, answer]);
    await start(world);
    assert.deepEqual([world.micStopped, world.contextClosed, shown(world)], [true, true, state]);
    assert.deepEqual(world.sockets, []);
    assert.equal(posts(world).length, 1); // an answer of admission is final: the POST is not sent again
  });
}

test("a session that waits shows its place and asks every 2 s; a mic packet from the relay ends it", async (t) => {
  const waits = timers(t);
  const world = await visit(t, [
    { id: "s5", state: "queued", position: 2 },
    { id: "s5", state: "queued", position: 1 },
    { id: "s5", state: "starting" },
    { id: "s5", state: "ready", ticket: "T5" },
  ]);
  const started = start(world);
  await settle();
  assert.deepEqual([shown(world), world.$("position").textContent, world.requests.length], [["queued"], 2, 1]);
  assert.equal(waits[0][0], 2000);
  waits[0][1]();
  await settle();
  assert.deepEqual([shown(world), world.$("position").textContent, world.requests.length], [["queued"], 1, 2]);
  assert.deepEqual(world.requests[1], ["GET", `${API}/s5`, undefined]);
  waits[1][1]();
  await settle();
  assert.deepEqual([shown(world), world.requests.length, world.sockets], [["starting"], 3, []]);
  waits[2][1]();
  await started;
  assert.deepEqual(waits.map(([ms]) => ms), [2000, 2000, 2000]);
  const socket = open(world, READY);
  assert.deepEqual([socket.sent, shown(world)], [[hello("T5")], ["conversation"]]);
  socket.onmessage({ data: Uint8Array.from(Buffer.from(VECTORS.audio[1].hex, "hex")).buffer }); // kind mic
  assert.deepEqual([socket.readyState, world.micStopped], [WebSocket.CLOSED, true]);
  assert.deepEqual(shown(world), ["ended", "connection"]);
});

for (const text of ['{"type":"pong"}', hello("T"), "5", "not JSON"]) {
  test(`a text that protocol v2 does not have ends the session as connection: ${text}`, async (t) => {
    const world = await visit(t, [{ id: "s6", state: "ready", ticket: "T" }]);
    await start(world);
    const socket = open(world, READY);
    socket.onmessage({ data: text });
    assert.deepEqual([socket.readyState, socket.sent], [WebSocket.CLOSED, [hello("T")]]); // closed without `end`
    assert.deepEqual([world.micStopped, world.contextClosed, shown(world)], [true, true, ["ended", "connection"]]);
  });
}

test("the page ends a session that the relay has not closed 3 s after its deadline, as connection", async (t) => {
  const world = await visit(t, [{ id: "s7", state: "ready", ticket: "T" }]);
  await start(world);
  const socket = open(world, READY);
  world.now = 1000 * READY.deadline + 3000;
  world.mic(0);
  assert.deepEqual([packets(socket).length, world.$("remaining").textContent], [1, "0:00"]);
  assert.deepEqual(shown(world), ["conversation"]);
  world.now += 1;
  world.mic(0);
  assert.deepEqual([packets(socket).length, socket.sent.at(-1)], [1, END]);
  assert.deepEqual([world.micStopped, world.contextClosed, shown(world)], [true, true, ["ended", "connection"]]);
});

test("while the gateway does not answer, the POST goes again every 2 s with its key and starting shows", async (t) => {
  const waits = timers(t);
  const world = await visit(t, [
    NONE,
    NONE,
    { id: "s8", state: "queued", position: 1 },
    { id: "s8", state: "ready", ticket: "T8" },
  ]);
  const started = start(world);
  await settle();
  assert.deepEqual([shown(world), world.requests.length, waits.length], [["starting"], 1, 1]);
  waits[0][1]();
  await settle();
  assert.deepEqual([shown(world), world.requests.length, waits.length], [["starting"], 2, 2]);
  waits[1][1]();
  await settle();
  assert.deepEqual([shown(world), world.requests.length, world.sockets], [["queued"], 3, []]);
  waits[2][1]();
  await started;
  const [first, ...others] = posts(world);
  assert.match(first.key, /^[0-9a-f-]{36}$/);
  assert.deepEqual(others, [first, first]); // the same request key: admission answers them with one session
  assert.deepEqual(world.requests[3], ["GET", `${API}/s8`, undefined]);
  assert.deepEqual(waits.map(([ms]) => ms), [2000, 2000, 2000]);
  assert.deepEqual([open(world).sent, shown(world), world.micStopped], [[hello("T8")], ["starting"], false]);
});

// The second case is a page whose POSTs are 4 s apart, as when a token of the bot check takes 2 s.
for (const [apart, last] of [
  [2000, 31],
  [4000, 16],
]) {
  const title = `a gateway that never answers, POSTs ${apart} ms apart: ${last} with one key in 60 s`;
  test(`${title}, then the page ends as connection`, async (t) => {
    const waits = timers(t);
    const world = await visit(t, Array(40).fill(NONE));
    const started = start(world);
    for (let sent = 1; sent < last; sent += 1) {
      await settle();
      assert.deepEqual([world.requests.length, waits.length, shown(world)], [sent, sent, ["starting"]]);
      world.now += apart;
      waits.at(-1)[1]();
    }
    await started;
    assert.deepEqual([world.requests.length, new Set(world.requests.map(String)).size], [last, 1]);
    assert.deepEqual([waits.length, new Set(waits.map(([ms]) => ms))], [last - 1, new Set([2000])]);
    assert.deepEqual([world.micStopped, world.contextClosed, shown(world)], [true, true, ["ended", "connection"]]);
    assert.deepEqual(world.sockets, []);
  });
}

test("an answer with a status that is not JSON is not asked for again: the page ends as connection", async (t) => {
  const waits = timers(t);
  const world = await visit(t, [new SyntaxError("Unexpected token '<'"), { id: "s9", state: "ready", ticket: "T" }]);
  await start(world);
  assert.deepEqual([world.requests.length, waits, shown(world)], [1, [], ["ended", "connection"]]);
});

test("a visitor who cancels while the gateway does not answer sends nothing more", async (t) => {
  const waits = timers(t);
  const world = await visit(t, [NONE, { id: "s10", state: "ready", ticket: "T" }]);
  const started = start(world);
  await settle();
  assert.deepEqual(shown(world), ["starting"]);
  cancel(world);
  assert.deepEqual([world.micStopped, world.contextClosed, shown(world)], [true, true, ["ended", "cancelled"]]);
  waits[0][1]();
  await started;
  assert.deepEqual([world.requests.length, world.sockets, shown(world)], [1, [], ["ended", "cancelled"]]);
});

for (const [end, answer, sent] of [
  ["without an answer, nothing more is sent", NONE, ["POST", "POST"]],
  ["with a session, the session is given up", { id: "s13", state: "starting" }, ["POST", "POST", "DELETE"]],
]) {
  test(`a visitor who cancels while a POST is on its way: when it ends ${end}`, async (t) => {
    const waits = timers(t);
    const second = Promise.withResolvers();
    const world = await visit(t, [NONE, second.promise, {}]);
    const started = start(world);
    await settle();
    waits[0][1]();
    await settle();
    cancel(world);
    second.resolve(answer);
    await started;
    assert.deepEqual([world.requests.map(([method]) => method), waits.length], [sent, 1]);
    assert.deepEqual([world.sockets, shown(world)], [[], ["ended", "cancelled"]]);
  });
}

test("with a site key the widget of the bot check comes at the start button; every POST has a new token", async (t) => {
  const waits = timers(t);
  const world = await visit(t, [NONE, { id: "s11", state: "ready", ticket: "T11" }], undefined, KEYED);
  const { $ } = world;
  $("consent").checked = true;
  $("consent").onchange();
  await $("check").onclick();
  voice(world);
  assert.deepEqual([world.scripts, world.head, world.requests, $("bot").hidden], [[], [], [], true]);

  const started = $("start").onclick();
  await settle();
  assert.deepEqual(world.scripts.map((script) => script.src), [WIDGET]);
  assert.deepEqual([world.head, world.requests, $("bot").hidden], [world.scripts, [], false]); // no token, no POST
  const { container, options } = load(world);
  assert.deepEqual([container, options.sitekey, world.requests], ["#bot", SITE_KEY, []]);
  assert.deepEqual([options.retry, options["refresh-expired"]], ["never", "never"]); // it works only when asked
  options.callback("token 1");
  await settle();
  assert.deepEqual(posts(world).map(({ bot }) => bot), ["token 1"]);
  assert.deepEqual([$("bot").hidden, shown(world)], [true, ["starting"]]);

  waits[0][1](); // the POST had no answer: the widget is asked for the token of the next one
  await settle();
  assert.deepEqual([world.resets, world.requests.length, $("bot").hidden], [["w1"], 1, false]);
  options.callback("token 2");
  await started;
  const [first, second] = posts(world);
  assert.deepEqual([second.bot, second.key, world.scripts.length], ["token 2", first.key, 1]);
  assert.deepEqual([open(world).sent, $("bot").hidden], [[hello("T11")], true]);
});

/** Turnstile refuses what the page asks for, as it does for a site key that is none. */
function refuse() {
  throw new Error('Invalid input for parameter "sitekey"');
}

for (const [title, fail] of [
  ["that cannot be loaded", (world) => world.head[0].onerror()],
  ["whose script brings no Turnstile", (world) => world.head[0].onload()],
  ["that cannot be rendered", (world) => (globalThis.turnstile = { render: refuse }) && world.head[0].onload()],
  ["that reports an error", (world) => load(world).options["error-callback"]("110200")],
]) {
  test(`a widget ${title} closes the page with the text of the bot check, and nothing is sent`, async (t) => {
    const world = await visit(t, [{ id: "s12", state: "ready", ticket: "T" }], undefined, KEYED);
    const started = start(world);
    await settle();
    fail(world);
    await started;
    assert.deepEqual([world.micStopped, world.contextClosed, shown(world)], [true, true, ["closed", "bot"]]);
    assert.deepEqual([world.requests, world.sockets, world.$("bot").hidden], [[], [], true]);
  });
}

test("a connection that closes without `closed` ends the session as connection", async (t) => {
  const world = await visit(t, [{ id: "s15", state: "ready", ticket: "T" }]);
  await start(world);
  const socket = open(world, READY);
  socket.readyState = WebSocket.CLOSED;
  socket.onclose();
  assert.deepEqual([world.micStopped, world.contextClosed, shown(world)], [true, true, ["ended", "connection"]]);
  assert.deepEqual(socket.sent, [hello("T")]);
});

test("a microphone that goes away ends the session as suspended, and the relay is told", async (t) => {
  const world = await visit(t, [{ id: "s16", state: "ready", ticket: "T" }]);
  await start(world);
  const socket = open(world, READY);
  world.track.onended();
  assert.deepEqual([socket.sent.at(-1), world.contextClosed, shown(world)], [END, true, ["ended", "suspended"]]);
});

test("leaving the page does nothing before start, gives a wait up and ends a conversation", async (t) => {
  timers(t);
  let world = await visit(t, []);
  world.listeners.pagehide();
  assert.deepEqual([shown(world), world.requests], [["available"], []]);

  world = await visit(t, [{ id: "s17", state: "queued", position: 1 }, {}]);
  start(world);
  await settle();
  world.listeners.pagehide();
  assert.deepEqual(world.requests.at(-1), ["DELETE", `${API}/s17`, undefined]);
  assert.deepEqual(world.kept, [false, true]); // the DELETE is sent even from a page that is on its way out
  assert.deepEqual([world.micStopped, world.contextClosed, shown(world)], [true, true, ["ended", "cancelled"]]);

  world = await visit(t, [{ id: "s18", state: "ready", ticket: "T" }]);
  await start(world);
  const socket = open(world, READY);
  world.listeners.pagehide();
  assert.deepEqual([socket.sent.at(-1), world.micStopped, shown(world)], [END, true, ["ended", "cancelled"]]);
  assert.equal(world.requests.length, 1); // the session had begun: admission is not told
});

test("a visitor who cancels in the queue gives the place up and asks admission no more", async (t) => {
  const waits = timers(t);
  const world = await visit(t, [{ id: "s19", state: "queued", position: 3 }, {}, { id: "s19", state: "ready" }]);
  const started = start(world);
  await settle();
  cancel(world);
  waits[0][1]();
  await started;
  await settle();
  assert.deepEqual(world.requests.map(([method]) => method), ["POST", "DELETE"]);
  assert.deepEqual([world.sockets, world.micStopped, shown(world)], [[], true, ["ended", "cancelled"]]);
});

test("a visitor who cancels while a GET is on its way does not connect when it answers `ready`", async (t) => {
  const waits = timers(t);
  const get = Promise.withResolvers();
  const world = await visit(t, [{ id: "s20", state: "queued", position: 1 }, get.promise, {}]);
  const started = start(world);
  await settle();
  waits[0][1]();
  await settle();
  cancel(world);
  get.resolve({ id: "s20", state: "ready", ticket: "T" });
  await started;
  assert.deepEqual(world.requests.map(([method]) => method), ["POST", "GET", "DELETE"]);
  assert.deepEqual([world.sockets, shown(world)], [[], ["ended", "cancelled"]]);
});

test("a visitor who cancels after `hello` tells the relay and admission, and hears the relay no more", async (t) => {
  const world = await visit(t, [{ id: "s21", state: "ready", ticket: "T" }, {}]);
  await start(world);
  const socket = open(world);
  cancel(world);
  assert.deepEqual([socket.sent, shown(world)], [[hello("T"), END], ["ended", "cancelled"]]);
  assert.deepEqual(world.requests.map(([method]) => method), ["POST", "DELETE"]);
  assert.deepEqual([socket.onmessage, socket.onclose], [null, null]); // a late `ready` begins no conversation
  world.mic(2000);
  assert.equal(socket.sent.length, 2);
});

test("the texts name the limits of the server: its defaults, then those of the answer to a POST", async (t) => {
  const named = { session_s: 90, silence_s: 45, visitor_sessions: 3, head_s: 52, head_wait_s: 120 };
  const world = await visit(t, [{ reason: "quota", limits: named }]);
  assert.deepEqual(limits(world), [1, "minutes", 20, 20, 2]); // a session of 60 s reads as 1 minute
  assert.deepEqual(world.fills.map((span) => span.dataset.fill).sort(), [
    ...["head", "head_wait", "reset", "reset", "session", "silence_s", "silence_s", "visitor_sessions"], // all written
  ]);
  // The owner's line of the head: "about 30 seconds, at most 1 minute", from the estimate of 34.5 s and the 60 s.
  assert.deepEqual([...filled(world, "head"), ...filled(world, "head_wait")], [30, 1]);
  await start(world);
  assert.deepEqual([shown(world), limits(world)], [["closed", "quota"], [90, "seconds", 45, 45, 3]]);
  assert.deepEqual([...filled(world, "head"), ...filled(world, "head_wait")], [50, 2]);

  const session = { id: "s22", state: "ready", ticket: "T", limits: { ...named, session_s: 120 } };
  const longer = await visit(t, [session]);
  await start(longer);
  open(longer, READY).onmessage({ data: JSON.stringify({ ...CLOSED, reason: "silence" }) });
  assert.deepEqual([shown(longer), limits(longer)], [["ended", "silence"], [2, "minutes", 45, 45, 3]]);

  const without = await visit(t, [{ reason: "quota" }]); // a server that names no limits: the defaults stay
  await start(without);
  assert.deepEqual([shown(without), limits(without)], [["closed", "quota"], [1, "minutes", 20, 20, 2]]);
});

// The next 00:00 UTC is 11 December, 0:00: in Tokyo the 11th has begun, in Los Angeles the 10th has eight hours left.
for (const [zone, time] of [
  ["Asia/Tokyo", /^12月11日 9:00 (JST|GMT\+9)$/],
  ["America/Los_Angeles", /^12月10日 16:00 (GMT-8|PST)$/],
]) {
  test(`the day's cap and the quota name the next 00:00 UTC as the time of a visitor in ${zone}`, async (t) => {
    const home = process.env.TZ;
    t.after(() => (home === undefined ? delete process.env.TZ : (process.env.TZ = home)));
    process.env.TZ = zone;
    t.mock.method(Date, "now", () => NOON);
    for (const reason of ["budget", "quota"]) {
      const world = await visit(t, [{ reason }]);
      await start(world);
      const [first, second] = filled(world, "reset");
      assert.deepEqual([shown(world), first], [["closed", reason], second]);
      assert.match(first, time);
    }
  });
}

test("a visitor refused a second before 00:00 UTC is told that time, and one refused at it the next", async (t) => {
  const home = process.env.TZ;
  t.after(() => (home === undefined ? delete process.env.TZ : (process.env.TZ = home)));
  process.env.TZ = "UTC";
  const midnight = Date.UTC(2026, 11, 11);
  for (const [now, day] of [[midnight - 1000, 11], [midnight, 12]]) {
    t.mock.method(Date, "now", () => now);
    const world = await visit(t, [{ reason: "budget" }]);
    await start(world);
    assert.match(filled(world, "reset")[0], new RegExp(`^12月${day}日 0:00 UTC$`));
  }
});

test("the top page, a wait and a conversation show no contact, and no address is on the page", async (t) => {
  const waits = timers(t);
  const world = await visit(t, [
    { id: "s23", state: "queued", position: 1 },
    { id: "s23", state: "starting" },
    { id: "s23", state: "ready", ticket: "T" },
  ]);
  assert.deepEqual([shown(world), contact(world)], [["available"], NO_CONTACT]);
  await world.$("check").onclick();
  voice(world);
  assert.deepEqual([told(world), contact(world)], [["heard"], NO_CONTACT]);
  const started = world.$("start").onclick();
  for (const state of ["queued", "starting"]) {
    await settle();
    assert.deepEqual([shown(world), contact(world)], [[state], NO_CONTACT]);
    waits.at(-1)[1]();
  }
  await started;
  open(world, READY);
  assert.deepEqual([shown(world), contact(world)], [["conversation"], NO_CONTACT]);
});

// Every refusal of admission that the page has a text for, and two that it has none for.
for (const reason of ["budget", "closed", "quota", "full", "bot", "other", "mismatch", "a reason added later"]) {
  test(`a visitor whom admission refuses with "${reason}" is shown the owner's contact`, async (t) => {
    const world = await visit(t, [{ reason }]);
    await start(world);
    assert.deepEqual([shown(world)[0], contact(world)], ["closed", CONTACT]);
  });
}

test("a visitor whom the bot check does not pass is shown the owner's contact", async (t) => {
  const world = await visit(t, [], undefined, KEYED);
  const started = start(world);
  await settle();
  world.head[0].onerror();
  await started;
  assert.deepEqual([shown(world), contact(world)], [["closed", "bot"], CONTACT]);
});

test("a check that the browser or its audio fails shows the owner's contact; a refused or missing microphone does not", async (t) => {
  let name = "TypeError";
  const world = await visit(t, [], async () => {
    throw Object.assign(new Error("no microphone"), { name });
  });
  await world.$("check").onclick();
  assert.deepEqual([told(world), contact(world)], [["unsupported"], CONTACT]);
  for (name of ["NotAllowedError", "NotFoundError"]) {
    await world.$("check").onclick(); // the visitor tries again: the contact goes, and so does the address
    assert.deepEqual([told(world).length, contact(world)], [1, NO_CONTACT], name);
  }
  name = "NotReadableError";
  await world.$("check").onclick();
  assert.deepEqual([told(world), contact(world)], [["failed"], CONTACT]);
});

test("a visitor whose browser does not load the worklets is shown the owner's contact", async (t) => {
  const world = await visit(t, []);
  world.noWorklets = true;
  await world.$("check").onclick();
  assert.deepEqual([told(world), contact(world), shown(world)], [["failed"], CONTACT, ["available"]]);
  assert.equal(world.$("consent").disabled, true); // the visitor cannot start
});

// The reasons of the relay's `closed` (spec 07) and one that it does not have yet.
for (const [reason, fault] of [
  ["end", false],
  ["deadline", false],
  ["silence", false],
  ["sequence", true],
  ["stale", true],
  ["protocol", true],
  ["ticket", true],
  ["engine", true],
  ["a reason added later", true],
]) {
  test(`a session that the relay closes with "${reason}" shows ${fault ? "the owner's" : "no"} contact`, async (t) => {
    const world = await visit(t, [{ id: "s24", state: "ready", ticket: "T" }]);
    await start(world);
    open(world, READY).onmessage({ data: JSON.stringify({ ...CLOSED, reason }) });
    assert.deepEqual([shown(world)[0], contact(world)], ["ended", fault ? CONTACT : NO_CONTACT]);
  });
}

// The ends of the page itself.
for (const [reason, fault, end] of [
  ["end", false, (world) => world.buttons.find((button) => button.dataset.leave === "end").onclick()],
  ["cancelled", false, cancel],
  ["suspended", true, (world) => world.track.onended()],
  ["connection", true, (world) => world.sockets[0].onclose()],
]) {
  test(`a session that the page ends as ${reason} shows ${fault ? "the owner's" : "no"} contact`, async (t) => {
    const world = await visit(t, [{ id: "s25", state: "ready", ticket: "T" }, {}]);
    await start(world);
    open(world, READY);
    end(world);
    assert.deepEqual([shown(world), contact(world)], [["ended", reason], fault ? CONTACT : NO_CONTACT]);
  });
}

test("a wait that admission ends, a countdown that runs out, and a server that does not answer, show the owner's contact", async (t) => {
  const lost = await visit(t, [{ id: "s26", state: "ended" }]);
  await start(lost);
  assert.deepEqual([shown(lost), contact(lost)], [["ended", "ticket"], CONTACT]);
  const silent = await visit(t, [new SyntaxError("Unexpected token '<'")]);
  await start(silent);
  assert.deepEqual([shown(silent), contact(silent)], [["ended", "connection"], CONTACT]);
});

test("a microphone that goes away during its check shows the contact, and a late packet leaves it", async (t) => {
  const world = await visit(t, []);
  await world.$("check").onclick();
  voice(world, 24);
  world.track.onended();
  assert.deepEqual([shown(world), contact(world)], [["ended", "suspended"], CONTACT]);
  world.mic(3000); // a packet that was on its way: the check hears its voice now
  assert.deepEqual([told(world), contact(world)], [["heard"], CONTACT]);
});
