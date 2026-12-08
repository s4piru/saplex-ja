/** Measurement mode of the page (docs/spec/07-serving.md, "Web client"): how long a visitor waits for the agent to
 * answer and to stop, on one clock, the sample frames of the AudioContext.
 *
 * In this mode the playout worklet tells one line per call, [frame, level of the microphone, level of what it
 * plays]: both levels are peaks of that call, of full scale. A line holds no audio, and the lines stay in the page.
 * No time of the server and no clock of the page is used. */

import { SAMPLE_RATE } from "./protocol.js";

const TURN_MS = 1040; // speech shorter than this is no turn: 13 frames of an engine, as a take-over of spec 06
const QUIET_MS = 480; // quiet of at most this long does not end a turn: 6 frames, as in spec 06
const HEARD_MS = 500; // the microphone hears a burst of the calibration at most this long after it was played
const BURSTS = 5; // of the calibration
const EVERY_MS = 1000; // from one burst to the next
// A burst: 0.1 s of 1 kHz at half of full scale, as the playout worklet takes the audio of the agent.
const BURST = Int16Array.from({ length: SAMPLE_RATE / 10 }, (_, i) => 16384 * Math.sin((Math.PI * i) / 12));
const RAW = { echoCancellation: false, noiseSuppression: false, autoGainControl: false }; // or no burst comes back

/** The stretches of `log` in which the level in `column` is beyond `peak`, as [first frame, frame of the first line
 * behind it]. A stretch that the log does not end is over at its last line. */
export function stretches(log, column, peak) {
  const found = [];
  let loud = false;
  for (const line of log) {
    if (line[column] > peak === loud) continue;
    loud = !loud;
    if (loud) found.push([line[0], log.at(-1)[0]]);
    else found.at(-1)[1] = line[0];
  }
  return found;
}

/** The turns of one side, from its stretches at `rate` frames a second. */
export function turns(stretches, rate) {
  const joined = [];
  for (const [start, end] of stretches) {
    if (joined.length && 1000 * (start - joined.at(-1)[1]) <= QUIET_MS * rate) joined.at(-1)[1] = end;
    else joined.push([start, end]);
  }
  return joined.filter(([start, end]) => 1000 * (end - start) >= TURN_MS * rate);
}

/** What the turns of the visitor and of the agent say, in frames. Every turn of the visitor is looked at twice.
 * Where it begins: inside a turn of the agent, `stop` is the time until that turn ends, if it ends before the
 * visitor's does (`unstopped` counts the others); in quiet, `onset` is the time until the agent begins, if it does
 * so inside the visitor's turn. Where it ends: inside a turn of the agent, `offset` is the time until that turn
 * ends; in quiet, `response` is the time until the agent begins, if it does so before the visitor's next turn.
 * `response` and `stop` are the latencies of a conversation. `onset` and `offset` are the delay of the whole path
 * with an engine that echoes the visitor, as the fake engine does, and mean nothing with any other. */
export function latencies(visitor, agent) {
  const found = { response: [], stop: [], unstopped: 0, onset: [], offset: [] };
  const around = (frame) => agent.find(([start, end]) => start <= frame && frame < end);
  const behind = (frame) => agent.find(([start]) => start >= frame);
  visitor.forEach(([start, end], i) => {
    const interrupted = around(start);
    if (!interrupted) {
      if (behind(start)?.[0] < end) found.onset.push(behind(start)[0] - start);
    } else if (interrupted[1] < end) {
      found.stop.push(interrupted[1] - start);
    } else {
      found.unstopped += 1;
    }
    const next = visitor[i + 1]?.[0] ?? Infinity;
    if (around(end)) found.offset.push(around(end)[1] - end);
    else if (behind(end)?.[0] < next) found.response.push(behind(end)[0] - end);
  });
  return found;
}

/** The quantile `q` of `values` by the nearest rank, as spec 06 has it. */
export function quantile(values, q) {
  const sorted = values.toSorted((a, b) => a - b);
  return sorted[Math.max(1, Math.ceil(q * sorted.length)) - 1];
}

/** The delay, in frames, from the playout worklet through the loudspeaker and the microphone back to the worklet:
 * one for every burst in `played` that the microphone, quiet when the burst left, heard within HEARD_MS. */
export function loopback(played, heard, rate) {
  return played.flatMap(([left]) => {
    const [start] = heard.find(([, end]) => end > left) ?? [];
    return start >= left && 1000 * (start - left) <= HEARD_MS * rate ? [start - left] : [];
  });
}

/** Keep the lines that the playout worklet tells from now on, and return them. */
export function listen(playout) {
  const log = [];
  playout.port.onmessage = (event) => log.push(event.data);
  return log;
}

/** Play the bursts and listen for them on a microphone of its own, without the echo cancellation that takes the
 * sound of the page out of the microphone of the session. Returns the loopback delays and, for a device on which
 * no burst comes back, the delays that the browser reports for its output and for `track`, in seconds. */
export async function calibrate(context, playout, track, peaks) {
  const raw = await navigator.mediaDevices.getUserMedia({ audio: RAW });
  const source = context.createMediaStreamSource(raw);
  source.connect(playout);
  const log = listen(playout);
  for (let burst = 0; burst < BURSTS; burst += 1) {
    playout.port.postMessage(BURST);
    await new Promise((resolve) => setTimeout(resolve, EVERY_MS));
  }
  playout.port.onmessage = null;
  source.disconnect();
  for (const opened of raw.getTracks()) opened.stop();
  return {
    loopback: loopback(stretches(log, 2, peaks.agent), stretches(log, 1, peaks.mic), context.sampleRate),
    reported: [context.baseLatency, context.outputLatency, track.getSettings().latency],
  };
}

/** The text for the ended page: the calibration, then every kind of latency in ms with the calibration
 * added, which moves it from the worklets to the mouth and the ear of the visitor. */
export function report(log, peaks, rate, { loopback, reported }) {
  const ms = (frames) => Math.round((1000 * frames) / rate);
  const sum = reported.reduce((total, seconds) => total + (seconds ?? 0), 0);
  const added = loopback.length ? quantile(loopback, 0.5) : sum * rate;
  const visitor = turns(stretches(log, 1, peaks.mic), rate);
  const agent = turns(stretches(log, 2, peaks.agent), rate);
  const { unstopped, ...kinds } = latencies(visitor, agent);
  const names = {
    response: "response latency (the visitor's turn ends -> the agent's begins)",
    stop: "stop latency (the visitor begins in the agent's turn -> that turn ends)",
    onset: "path delay at the start (an engine that echoes: the visitor begins -> the agent begins)",
    offset: "path delay at the end (an engine that echoes: the visitor ends -> the agent ends)",
  };
  const line = (name, frames) => {
    const values = frames.map((count) => ms(count + added));
    if (!values.length) return `${name}: n 0`;
    const [median, p90] = [quantile(values, 0.5), quantile(values, 0.9)];
    return `${name}: n ${values.length}, median ${median}, p90 ${p90}: ${values.join(" ")}`;
  };
  const told = reported.map((seconds) => (seconds === undefined ? "?" : Math.round(1000 * seconds)));
  return [
    `measurement mode: frames of the AudioContext at ${rate} Hz, given in ms`,
    `loopback: ${loopback.length} of ${BURSTS} bursts heard: ${loopback.map(ms).join(" ")}`,
    `the browser reports (base, output, microphone): ${told.join(" ")}`,
    `added to every latency below: ${ms(added)} (${loopback.length ? "the median loopback" : "what the browser reports"})`,
    `turns: visitor ${visitor.length}, agent ${agent.length}; the agent did not stop for ${unstopped}`,
    ...Object.entries(kinds).map(([kind, frames]) => line(names[kind], frames)),
  ].join("\n");
}
