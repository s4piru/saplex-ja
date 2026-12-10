/** The page of the demo: consent, microphone check, queue, conversation (docs/spec/07-serving.md, "Web client").
 * Every text that a visitor reads is in index.html; this script shows and hides it and fills in the numbers and
 * the owner's contact.
 * Nothing leaves the device and nothing but the files of the site is loaded before the visitor has consented, the
 * microphone check has heard a voice and the visitor has pressed start, and audio leaves it only as mic packets to
 * the relay, from `ready` to the end. */

import { calibrate, listen, report } from "./measure.js";
import { AGENT, END, MIC, MIC_SAMPLES, SAMPLE_RATE, hello, packAudio, unpackAudio } from "./protocol.js";

// The server: admission and the relay. All that the page takes for granted about it is in this block.
//   POST   /api/session       {"key", "bot"}  a new session
//   GET    /api/session/{id}                  the session, every 2 s while it waits
//   DELETE /api/session/{id}                  the session is given up before it has begun
//   GET    /api/session/{id}?wait             the same, from a visitor who waits for the head
// The answer is the session, {"id", "state"} with "position" while it is `queued` and "ticket" once it is `ready`,
// or {"reason"} if admission refuses; "estimate", the seconds that the wait has left, while it is `queued` or
// `starting`. The answer to a POST has "limits" as well: those in force, as `limits` below. While the server builds
// its head, the answer of a session that waits or is ready has "building": true, and one that is `ready` holds the
// slot on a countdown, "phase" with the seconds "left" of it (spec 07, "While the head is built"); in the phase
// `wait`, "estimate" is that of the head. The `ready` of the relay says "building" to a conversation that asked for
// the head before it was built: that one runs with the head off.
// The server is on another origin than the page: admission answers a request that names the origin of the page,
// and a browser names none in a GET to the origin of the page itself. SERVER is the address of the gateway of the
// deployment; until the owner writes it here, it is a server on the machine of whoever tries the page.
// The bot check of the gateway is Turnstile of Cloudflare, and "bot" is the token of its widget. SITE_KEY is the
// site key of the widget that the owner has made for the host name of the page. While it is empty the page has no
// widget, loads nothing from Cloudflare and sends an empty "bot": for a server whose bot check is a stand-in.
const SERVER = "http://127.0.0.1:8001";
const SITE_KEY = "";
// HEAD says whether the server offers the head: the worker has a head pack (SAPLEX_HEAD). Only then does the page
// show the choice, on or off at first as HEAD_ON says (decided at M7-D5) and open until the page connects to the
// relay; else every `hello` says no head.
const HEAD = false;
const HEAD_ON = false;
// BLOG is the address of the owner's blog post about the demo; the text of its link is in index.html. While either
// is empty the page shows no link.
const BLOG = "";
// The limits that the texts of the page name: the defaults of the server (tests/serve/test_admission.py holds them
// equal), until the answer to a POST names those in force. The notice before the start always says these: a
// deployment with other limits changes them here too (scripts/smoke_deploy.py `refused` compares the two).
const limits = { session_s: 60, silence_s: 20, visitor_sessions: 2, head_s: 34.5, head_wait_s: 60 };
// The owner's contact, in parts: the address is whole only in the page, while a screen that turns the visitor away
// shows (`contact`), and in no file of the site.
const CONTACT = ["s4piru", "gmail", "com"];
const NORMAL = ["end", "cancelled", "deadline", "silence"]; // a session that ended for any other reason had a fault
const DAY_MS = 86400000;
const TURNSTILE = "https://challenges.cloudflare.com/turnstile/v0/api.js?render=explicit";
const POLL_MS = 2000; // between two requests to admission
// A POST without an answer is sent again until this long after the first one. While the gateway has no container,
// the proxy in front of it answers 503 without the headers that let the page read an answer, so `fetch` fails as it
// does without a network. The deployment gives a container of the gateway 60 s to start.
const RETRY_MS = 60000;

async function admission(method, id, request) {
  const response = await fetch(`${SERVER}/api/session${id ? `/${id}` : ""}`, {
    method,
    headers: request && { "Content-Type": "application/json" },
    body: request && JSON.stringify(request),
    keepalive: method === "DELETE", // giving up is sent even from a page that is on its way out
  });
  const answer = await response.json();
  Object.assign(limits, answer.limits);
  return answer;
}

const relay = () => new WebSocket(`${SERVER.replace(/^http/, "ws")}/ws`);

/** A promise that resolves `ms` milliseconds from now. */
const sleep = (ms) => new Promise((resolve) => setTimeout(resolve, ms));

/** Wait for `timer`, the next request to admission; true if `nudge` ended the wait sooner, which moves no request. */
const pause = (timer) => Promise.race([timer, new Promise((resolve) => (nudge = () => resolve(true)))]);

const MIC_PEAK = 256; // the relay takes a mic packet with a sample beyond this for speech (spec 07)
const AGENT_PEAK = 1024; // the page shows that the agent speaks for a packet of its audio with a sample beyond this
const VOICE = { packets: 25, of: 100 }; // the check has heard a voice when 0.5 s of the last 2 s were speech
const QUIET = 250; // mic packets without a voice heard after which the check gives its hint: 5 s
const WARN_S = 20; // the page warns when this much of the session is left
const OVERRUN_MS = 3000; // the page ends a session that the relay has not closed this long after its deadline
// Measurement mode, for whoever runs the demo: with `?measure` in its address the page finds the delay of the
// device before the microphone check and shows the latencies of the conversation when it has ended (spec 07).
const MEASURE = new URLSearchParams(location.search).has("measure");
const PEAKS = { mic: MIC_PEAK / 32768, agent: AGENT_PEAK / 32768 }; // of full scale, as the worklets have levels

const $ = (id) => document.getElementById(id);
const meters = document.querySelectorAll("meter");
const site = document.title;

let state = "available"; // the section of index.html that shows
let stream; // the microphone, from its check on
let context; // the AudioContext of the two worklets
let playout; // the worklet that plays the agent
let heard = false; // the microphone check has heard the visitor
let spoken = []; // until then: whether each of the last mic packets was speech, and how many packets have come
let checked = 0;
let widget; // id of the widget of the bot check, once it is on the page
let token; // the token of the bot check that the page waits for: the widget resolves or rejects it
let lease; // id of the session at admission, until the relay says that it has begun
let socket; // the connection to the relay
let seq = null; // `seq` of the next mic packet while a conversation runs
let ends; // performance.now() at the deadline of the conversation
let calibration; // measurement mode: the delay of the device
let waiting = false; // the visitor waits for the head
let pressed = false; // the visitor starts with the head, once it is built
let nudge; // ends a pause of the loop of `start` before its timer: the switch or a button of the head was pressed
let lines; // measurement mode: what the playout worklet has told since `ready`

const over = () => state === "ended" || state === "closed";

/** Write the numbers that the texts name: the limits, and the next 00:00 UTC, at which the day of the server's cap
 * and of a visitor's sessions turns over, as the time and the time zone of the visitor. */
function fill() {
  const whole = limits.session_s % 60 === 0; // minutes, or else seconds
  const when = { month: "long", day: "numeric", hour: "numeric", minute: "2-digit", timeZoneName: "short" };
  const reset = (Math.floor(Date.now() / DAY_MS) + 1) * DAY_MS;
  const numbers = {
    ...limits,
    session: whole ? limits.session_s / 60 : limits.session_s,
    head: Math.round(limits.head_s / 10) * 10, // the owner's line: "about 30 seconds, at most 1 minute"
    head_wait: limits.head_wait_s / 60,
    reset: new Intl.DateTimeFormat("ja-JP", when).format(reset),
  };
  for (const span of document.querySelectorAll("[data-fill]")) span.textContent = numbers[span.dataset.fill];
  $("minutes").hidden = !whole;
  $("seconds").hidden = whole;
}

/** Show the owner's contact, a mailto link, if the visitor is `turnedAway`; else take it and the address away. */
function contact(turnedAway) {
  const [name, host, ending] = CONTACT;
  const address = turnedAway ? `${name}@${host}.${ending}` : "";
  $("mail").textContent = address;
  if (turnedAway) $("mail").href = `mailto:${address}`;
  else $("mail").removeAttribute("href");
  $("contact").hidden = !turnedAway;
}

/** Show the section of the state `next` and, where it has paragraphs by reason, the one of `reason`. */
function show(next, reason) {
  state = next;
  fill();
  contact(next === "closed" || (next === "ended" && !NORMAL.includes(reason))); // refused, or ended by a fault
  // The choice of the head goes with the state that shows, above its button, until the conversation is over.
  const button = document.querySelector(`[data-state="${next}"] :is(#start, [data-leave])`);
  $("choice").hidden = !HEAD || !button;
  button?.parentElement.before($("choice"));
  for (const section of document.querySelectorAll("[data-state]")) {
    section.hidden = section.dataset.state !== next;
    if (section.hidden) continue;
    const reasons = [...section.querySelectorAll("[data-reason]")];
    const said = reasons.find((p) => p.dataset.reason === reason) ?? reasons.at(-1); // the last is for any other
    for (const p of reasons) p.hidden = p !== said;
    const heading = section.querySelector("h2");
    document.title = `${heading.textContent} | ${site}`;
    heading.focus(); // a screen reader announces the new state
  }
}

/** Show the estimate of the wait that is left, in seconds; none if it is undefined. */
function estimate(seconds) {
  for (const p of document.querySelectorAll("[data-estimate]")) {
    p.hidden = seconds === undefined;
    p.querySelector("span").textContent = seconds ?? "";
  }
}

/** Show the choice of the head to a visitor who `wants` it while the server builds it (spec 07, "While the head is
 * built"): from the queue or the start of the engine, then on the countdown of admission in `session`. */
function offer(session, wants) {
  const waits = ["queued", "starting"].includes(session.state);
  const phase = session.phase ?? (waits && session.building ? "choose" : undefined);
  $("window").hidden = !wants || !phase;
  for (const element of $("window").querySelectorAll("[data-phase]")) {
    element.hidden = !element.dataset.phase.split(" ").includes(phase);
  }
  $("wait").disabled = waiting;
  $("with").disabled = phase !== "press";
  $("countdown").hidden = session.left === undefined || phase === "wait";
  $("left").textContent = $("head-left").textContent = session.left ?? "";
  $("head-estimate").textContent = session.estimate ?? "";
}

/** Show the paragraph of the microphone check that `outcome` names, and no other. */
function tell(outcome) {
  for (const p of document.querySelectorAll("[data-mic]")) p.hidden = p.dataset.mic !== outcome;
  if (!over()) contact(["unsupported", "failed"].includes(outcome)); // what the visitor cannot put right
}

/** Open the microphone and the two worklets. Nothing is sent: the packets only move the level meter. */
async function checkMicrophone() {
  $("consent").disabled = $("check").disabled = true;
  tell();
  try {
    stream = await navigator.mediaDevices.getUserMedia({
      audio: { echoCancellation: true, noiseSuppression: true, autoGainControl: true },
    });
    stream.getTracks()[0].onended = () => leave("suspended"); // the microphone was unplugged
    try {
      context = new AudioContext({ sampleRate: SAMPLE_RATE });
    } catch {
      context = new AudioContext(); // at the rate of the device: the worklets resample
    }
    await context.audioWorklet.addModule("capture-worklet.js");
    await context.audioWorklet.addModule("playout-worklet.js");
    const capture = new AudioWorkletNode(context, "capture", { numberOfOutputs: 0 });
    const source = context.createMediaStreamSource(stream);
    source.connect(capture);
    playout = new AudioWorkletNode(context, "playout", {
      numberOfInputs: MEASURE ? 1 : 0,
      outputChannelCount: [1],
      processorOptions: { measure: MEASURE },
    });
    playout.connect(context.destination);
    context.onstatechange = () => {
      if (context.state !== "running") leave("suspended");
    };
    if (MEASURE) {
      calibration = await calibrate(context, playout, stream.getTracks()[0], PEAKS);
      source.connect(playout); // from here on the worklet tells the level of the microphone of the session
    }
    capture.port.onmessage = (event) => onPacket(event.data); // the check starts behind the bursts of a measurement
    $("mic").hidden = false;
    tell("speak");
  } catch (error) {
    closeAudio();
    const outcomes = { NotAllowedError: "denied", NotFoundError: "missing", TypeError: "unsupported" };
    tell(outcomes[error.name] ?? "failed");
    $("check").disabled = false;
  }
}

function closeAudio() {
  for (const track of stream?.getTracks() ?? []) track.stop();
  if (context) {
    context.onstatechange = null;
    context.close();
  }
  stream = context = undefined;
}

/** Every 20 ms of microphone: an Int16Array of 480 samples at 24 kHz from the capture worklet. */
function onPacket(pcm) {
  const peak = pcm.reduce((max, sample) => Math.max(max, Math.abs(sample)), 0);
  for (const meter of meters) meter.value = Math.max(meter.min, 20 * Math.log10(peak / 32768)); // dB of full scale
  if (!heard) {
    spoken = [...spoken.slice(1 - VOICE.of), peak > MIC_PEAK];
    checked += 1;
    if (spoken.filter(Boolean).length >= VOICE.packets) {
      heard = true;
      tell("heard");
      $("start").disabled = false;
    } else if (checked === QUIET) {
      tell("quiet"); // the meter has stayed low
    }
  }
  if (seq === null) return;
  if (performance.now() - ends > OVERRUN_MS) return leave("connection");
  socket.send(packAudio(MIC, seq, seq * MIC_SAMPLES, pcm));
  seq += 1;
  const left = Math.max(0, Math.ceil((ends - performance.now()) / 1000));
  $("remaining").textContent = `${Math.floor(left / 60)}:${String(left % 60).padStart(2, "0")}`;
  $("warning").hidden = left > WARN_S;
}

/** A new token of the bot check, for one POST: a token is good once, and the gateway spends it before it looks at
 * the request key. The first call loads the script of Turnstile, the one file that is not of the site, and renders
 * the widget; a later call resets the widget, which then works out the next token. The widget shows while it works,
 * because it may ask the visitor for a click. */
async function botToken() {
  if (!SITE_KEY) return "";
  token = Promise.withResolvers();
  $("bot").hidden = false;
  if (widget) {
    turnstile.reset(widget);
  } else {
    const script = document.createElement("script");
    script.src = TURNSTILE;
    script.onerror = token.reject;
    script.onload = () => {
      try {
        widget = turnstile.render("#bot", {
          sitekey: SITE_KEY,
          callback: (passed) => token.resolve(passed),
          "error-callback": () => token.reject(), // Turnstile then names its error code in the console
          retry: "never", // the page asks for every token itself and keeps none:
          "refresh-expired": "never", // between two POSTs the widget is at rest
        });
      } catch (error) {
        token.reject(error); // the script has brought no Turnstile, or Turnstile refuses what the page asks for
      }
    };
    document.head.append(script);
  }
  const passed = await token.promise;
  $("bot").hidden = true;
  return passed;
}

/** Send the POST for a session until admission answers, and return the answer; nothing if the page is over first.
 * Every POST has the same request key, so admission answers them all with one session. */
async function post() {
  const key = crypto.randomUUID();
  let until; // performance.now() at the end of the time for a POST that has no answer
  for (;;) {
    const bot = await botToken().catch(() => finish("closed", "bot")); // no widget, or it did not pass the visitor
    if (over()) return;
    try {
      return await admission("POST", "", { key, bot });
    } catch (error) {
      until ??= performance.now() + RETRY_MS;
      if (!(error instanceof TypeError) || performance.now() >= until) throw error; // an answer with a status is final
    }
    if (over()) return;
    if (state !== "starting") show("starting"); // most likely the gateway starts
    await sleep(POLL_MS); // which the switch does not cut short
    if (over()) return;
  }
}

/** Ask admission for a session and wait until it is ready, over or refused. The choice of the head is open until
 * the conversation begins: a session that is ready connects at once, unless the visitor wants the head and the server
 * still builds it; then the visitor chooses, on the countdown of admission (spec 07, "While the head is built"). */
async function start() {
  $("start").disabled = true;
  try {
    let session = await post();
    if (!session) return;
    lease = session.id;
    if (over()) return giveUp(); // the page was over before admission answered
    let counted; // the last answer had a countdown
    let timer; // until the next GET
    for (;;) {
      const wants = HEAD && $("head").checked;
      if (session.state === "ready" && (!wants || !session.phase || pressed)) return connect(session.ticket, wants);
      if (!["queued", "starting", "ready"].includes(session.state)) break;
      if (state !== session.state) show(session.state);
      $("position").textContent = session.position ?? "";
      estimate(session.estimate);
      offer(session, wants);
      counted = session.left !== undefined;
      timer ??= sleep(POLL_MS);
      const nudged = await pause(timer);
      if (over()) return;
      if (nudged) continue; // the switch or a button of the head: the last answer decides, the GET stays due
      timer = undefined;
      session = await admission("GET", waiting ? `${lease}?wait` : lease);
      if (over()) return;
    }
    // Admission ended the wait: the countdown ran out, or else the place or the slot is lost.
    if (session.state) finish("ended", counted ? "expired" : "ticket");
    else finish("closed", session.reason);
  } catch {
    leave("connection");
  }
}

/** Connect to the relay with the ticket, and the head on or off for the whole conversation. */
function connect(ticket, head) {
  if (state !== "starting") show("starting"); // the engine is warm: what is left to wait for is the relay
  estimate();
  $("window").hidden = true;
  $("head").checked = head;
  $("head").disabled = true; // the choice of the head is fixed now, for the whole conversation
  socket = relay();
  socket.binaryType = "arraybuffer";
  socket.onopen = () => socket.send(hello(ticket, head));
  socket.onmessage = (event) => {
    try {
      receive(event.data);
    } catch {
      socket.close(); // a message that the protocol does not have: whoever sent it is not told `end`
      leave("connection");
    }
  };
  socket.onclose = () => leave("connection"); // without `closed`: the connection or the relay broke
}

function receive(data) {
  if (data instanceof ArrayBuffer) {
    const { kind, pcm } = unpackAudio(data);
    if (kind !== AGENT) throw new RangeError("a mic packet from the relay");
    const speaks = pcm.some((sample) => Math.abs(sample) > AGENT_PEAK);
    $("speaking").hidden = !speaks;
    $("listening").hidden = speaks;
    playout.port.postMessage(pcm, [pcm.buffer]);
    return;
  }
  const message = JSON.parse(data);
  if (message.type === "ready") {
    if (message.building === true) {
      $("head").checked = false; // the head was asked for before it was built: it runs off
      $("building").hidden = false;
    }
    $("engine").textContent = message.engine;
    $("revision").textContent = message.revision;
    lease = undefined; // the session has begun: it ends on this connection
    ends = performance.now() + 1000 * message.deadline;
    seq = 0; // from here on every mic packet is sent
    if (MEASURE) lines = listen(playout);
    show("conversation");
  } else if (message.type === "token") {
    const cell = document.createElement("span");
    cell.dataset.kind = message.kind;
    cell.textContent = message.text;
    $("strip").append(cell);
    $("tokens").hidden = false;
    if (message.kind === "content") $("transcript").append(message.text);
  } else if (message.type === "closed") {
    finish("ended", message.reason);
  } else {
    throw new RangeError("a message that protocol v2 does not have");
  }
}

/** The visitor or the browser ends the session. The relay is told and closes the connection; the page waits for
 * no answer. */
function leave(reason) {
  if (over()) return;
  if (socket?.readyState === WebSocket.OPEN) socket.send(END);
  finish("ended", reason);
}

/** Stop capture and playback at once, and show why the session is over. */
function finish(next, reason) {
  if (over()) return;
  seq = null;
  if (lines) {
    $("measured").textContent = report(lines, PEAKS, context.sampleRate, calibration);
    $("measured").hidden = false;
  }
  closeAudio();
  if (socket) {
    socket.onopen = socket.onmessage = socket.onclose = null;
    if (socket.readyState === WebSocket.CONNECTING) socket.close();
  }
  giveUp();
  $("bot").hidden = true;
  show(next, reason);
}

/** Tell admission that a session which has not begun is given up: its place or the slot goes to the next visitor.
 * Nobody waits for the answer. */
function giveUp() {
  if (lease) admission("DELETE", lease).catch(() => {});
  lease = undefined;
}

fill();
$("choice").hidden = !HEAD;
$("head").checked = HEAD_ON;
$("blog").href = BLOG;
$("blog").hidden = !BLOG || !$("blog").textContent.trim();
$("consent").onchange = () => {
  $("check").disabled = !$("consent").checked;
};
$("check").onclick = checkMicrophone;
$("start").onclick = start;
// The choice of the head while the server builds it: each press is told to the loop of `start` at once.
$("head").onchange = () => {
  if (!$("head").checked) waiting = false;
  nudge?.();
};
$("wait").onclick = () => {
  waiting = true;
  if (lease) admission("GET", `${lease}?wait`).catch(() => {}); // admission learns it at once
  nudge?.();
};
$("with").onclick = () => {
  pressed = true;
  nudge?.();
};
$("without").onclick = () => {
  $("head").checked = waiting = false;
  nudge?.();
};
for (const button of document.querySelectorAll("[data-leave]")) button.onclick = () => leave(button.dataset.leave);
addEventListener("pagehide", () => {
  if (state !== "available") leave("cancelled"); // a visitor who goes away frees the place or the slot
});
