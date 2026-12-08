/** Tests of the measurement mode of the page (web/site/measure.js): its definitions, on levels made up here. The
 * mode as a visit has it, with the calibration, is in app.test.mjs, and the lines of the worklet in
 * worklets.test.mjs. */

import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import test from "node:test";

import { latencies, loopback, quantile, report, stretches, turns } from "../../web/site/measure.js";

const RATE = 48000;
const S = RATE; // frames of a second
const PEAKS = { mic: 1 / 128, agent: 1 / 32 };

test("a stretch runs from the first line beyond the peak to the first line behind it, or to the end of the log", () => {
  const log = [[0, 0, 0], [128, 0.008, 0.03], [256, 0.5, 0.04], [384, 1 / 128, 0.04], [512, 0.01, 1 / 32], [640, 0.01, 0]];
  assert.deepEqual(stretches(log, 1, PEAKS.mic), [[128, 384], [512, 640]]); // the peak itself is not beyond it
  assert.deepEqual(stretches(log, 2, PEAKS.agent), [[256, 512]]);
  assert.deepEqual(stretches([], 1, PEAKS.mic), []);
});

test("quiet of at most 0.48 s does not end a turn, and speech shorter than 1.04 s is none", () => {
  const speech = [[0, 24000], [47040, 72000], [95041, 150000], [240000, 289919], [384000, 433920]]; // 48000 a second
  assert.deepEqual(turns(speech, RATE), [[0, 72000], [95041, 150000], [384000, 433920]]);
  assert.deepEqual(turns([[0, 22050], [43218, 45864]], 44100), [[0, 45864]]); // 0.48 s of quiet, 1.04 s in all
  assert.deepEqual(turns([], RATE), []);
});

test("a conversation: the response runs from the end of the visitor's turn, the stop from its start", () => {
  const visitor = [[1 * S, 3 * S], [6 * S, 8 * S], [9 * S, 11 * S], [20 * S, 23 * S], [30 * S, 32 * S]];
  const agent = [[3.7 * S, 6.9 * S], [12 * S, 24 * S], [25 * S, 27 * S]];
  assert.deepEqual(latencies(visitor, agent), {
    response: [0.7 * S, S], // behind turns 1 and 3; turn 2 is followed by the visitor, turn 5 by nothing
    stop: [0.9 * S], // turn 2 began in the agent's first turn, which ended before it
    unstopped: 1, // turn 4 began and ended in the agent's second turn
    onset: [],
    offset: [S], // of turn 4: no latency of a conversation
  });
});

test("an engine that echoes: the delay of the path where the visitor's turn begins and where it ends", () => {
  const visitor = [[1 * S, 3 * S], [6 * S, 8 * S]];
  const agent = visitor.map(([start, end]) => [start + 0.4 * S, end + 0.45 * S]);
  const found = latencies(visitor, agent);
  assert.deepEqual(found, { response: [], stop: [], unstopped: 0, onset: [0.4 * S, 0.4 * S], offset: [0.45 * S, 0.45 * S] });
  assert.deepEqual(latencies(visitor, []), { response: [], stop: [], unstopped: 0, onset: [], offset: [] });
});

test("quantiles are those of the nearest rank", () => {
  const values = [70, 10, 100, 30, 20, 60, 50, 40, 90, 80];
  assert.deepEqual([quantile(values, 0.5), quantile(values, 0.9), quantile(values, 1)], [50, 90, 100]);
  assert.deepEqual([quantile([7], 0.5), quantile([7], 0.9), quantile([3, 9], 0.5)], [7, 7, 3]);
  assert.deepEqual(values.slice(0, 3), [70, 10, 100]); // in the order of the events still
});

test("a burst is heard by a microphone that was quiet when it left and is loud within 0.5 s", () => {
  const played = [[1 * S, 1.1 * S], [2 * S, 2.1 * S], [3 * S, 3.1 * S], [4 * S, 4.1 * S]];
  const heard = [[1.05 * S, 1.3 * S], [1.9 * S, 2.4 * S], [3.5 * S, 3.6 * S], [4.51 * S, 4.6 * S]];
  assert.deepEqual(loopback(played, heard, RATE), [0.05 * S, 0.5 * S]); // 2: loud before; 4: later than 0.5 s
  assert.deepEqual(loopback(played, [], RATE), []);
});

test("without a burst heard the latencies get what the browser reports, and the report says so", () => {
  // A turn of the visitor from 1 s to 3 s, echoed 0.4 s later; 128 frames a line.
  const log = Array.from({ length: (5 * S) / 128 }, (_, k) => {
    const at = (128 * k) / S;
    return [128 * k, at >= 1 && at < 3 ? 0.1 : 0, at >= 1.4 && at < 3.4 ? 0.5 : 0];
  });
  const text = report(log, PEAKS, RATE, { loopback: [], reported: [0.01, undefined, 0.02] }).split("\n");
  assert.deepEqual(text.slice(0, 5), [
    "measurement mode: frames of the AudioContext at 48000 Hz, given in ms",
    "loopback: 0 of 5 bursts heard: ",
    "the browser reports (base, output, microphone): 10 ? 20",
    "added to every latency below: 30 (what the browser reports)",
    "turns: visitor 1, agent 1; the agent did not stop for 0",
  ]);
  assert.match(text[5], /^response latency .*: n 0$/);
  assert.match(text[6], /^stop latency .*: n 0$/);
  assert.match(text[7], /^path delay at the start .*: n 1, median 430, p90 430: 430$/);
  assert.match(text[8], /^path delay at the end .*: n 1, median 430, p90 430: 430$/);
  const nothing = report([], PEAKS, RATE, { loopback: [], reported: [undefined, undefined, undefined] });
  assert.match(nothing, /bursts heard: \n.*: \? \? \?\nadded to every latency below: 0 .*\nturns: visitor 0, agent 0;/);
});

test("the measurement takes no time from the page or the server, and its texts are of the tasks of spec 06", () => {
  const source = readFileSync(new URL("../../web/site/measure.js", import.meta.url), "utf8");
  assert.equal(source.match(/\bDate\b|performance|currentTime|\.send\(/)?.[0], undefined);
  // A turn is a take-over of the evaluation: 13 frames of 80 ms, where quiet of 6 frames ends nothing.
  const spec = readFileSync(new URL("../../docs/spec/06-evaluation.md", import.meta.url), "utf8");
  assert.match(spec, /agent speech of at least 13 frames .*\n?.*quiet\s+of at most 6 frames does not end the speech/);
  assert.match(source, /^const TURN_MS = 1040;/m);
  assert.match(source, /^const QUIET_MS = 480;/m);
});
