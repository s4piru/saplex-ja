/** Tests of the two AudioWorklets of the page (web/site/capture-worklet.js, web/site/playout-worklet.js).
 *
 * Node has no audio thread, so the three names that a browser gives a worklet are set here: `sampleRate`, the base
 * class `AudioWorkletProcessor` with its port to the page, and `registerProcessor`. The tests then call `process`
 * as a browser does, with 128 samples per call. */

import assert from "node:assert/strict";
import test from "node:test";

const QUANTUM = 128;
const WIRE = 24000;
const PACKET = 480; // samples of a mic packet, 20 ms
const FRAME = 1920; // samples of an agent packet of an engine at 12.5 Hz, 80 ms

const processors = {};
globalThis.registerProcessor = (name, processor) => (processors[name] = processor);
globalThis.AudioWorkletProcessor = class {
  constructor() {
    this.posted = []; // what the worklet sent to the page; a browser copies a message, so does this port
    this.port = { postMessage: (message) => this.posted.push(message.slice()) };
  }
};
await import("../../web/site/capture-worklet.js");
await import("../../web/site/playout-worklet.js");

/** A worklet as a browser with an AudioContext of `rate` Hz creates it, with the options that the page gives. */
function worklet(name, rate, measure = false) {
  globalThis.sampleRate = rate;
  return new processors[name]({ processorOptions: { measure } });
}

/** Let the capture worklet hear `samples`, 128 per call. */
function capture(processor, samples) {
  for (let at = 0; at < samples.length; at += QUANTUM) {
    assert.equal(processor.process([[samples.subarray(at, at + QUANTUM)]]), true);
  }
}

/** Run the playout worklet until it has been called `calls` times in all. */
function play(processor, calls) {
  processor.outputs ??= [];
  while (processor.outputs.length < calls) {
    const output = new Float32Array(QUANTUM); // a browser hands over silence to be filled
    assert.equal(processor.process([], [[output]]), true);
    processor.outputs.push(output);
  }
}

/** All that the playout worklet has played, from its call `from` on. */
const played = (processor, from = 0) =>
  Float32Array.from(processor.outputs.slice(from).flatMap((output) => [...output]));

/** Sample `n` of a stream in which no sample is zero and one that is lost, repeated or out of place shows. */
const ramp = (n) => (n % 30000) + 1;
/** Agent packet `k` of that stream, as the relay sends it. */
const packet = (k) => Int16Array.from({ length: FRAME }, (_, i) => ramp(k * FRAME + i));
/** `count` samples of that stream from sample `first` on, as the loudspeaker gets them. */
const sound = (first, count) => Float32Array.from({ length: count }, (_, i) => ramp(first + i) / 32768);

for (const rate of [48000, 44100, 24000]) {
  test(`capture at ${rate} Hz: one minute of microphone is 3000 packets of 480 samples that carry the sound`, () => {
    const processor = worklet("capture", rate);
    const heard = Float32Array.from({ length: Math.ceil((60 * rate) / QUANTUM) * QUANTUM }, (_, i) =>
      Math.fround(0.5 * Math.sin((2 * Math.PI * 440 * i) / rate)),
    );
    capture(processor, heard);
    assert.equal(processor.posted.length, 3000);
    assert.ok(processor.posted.every((pcm) => pcm instanceof Int16Array && pcm.length === PACKET));
    const delay = rate === WIRE ? 0 : processor.resampler.taps / 2 / rate; // seconds, of the resampler
    let worst = 0;
    processor.posted.slice(1).forEach((pcm, k) => {
      pcm.forEach((sample, i) => {
        const n = (k + 1) * PACKET + i;
        worst = Math.max(worst, Math.abs(sample - 16384 * Math.sin(2 * Math.PI * 440 * (n / WIRE - delay))));
      });
    });
    assert.ok(worst < 3, `the largest error is ${worst.toFixed(2)} steps of PCM16`);
  });
}

test("capture: a sample goes on the wire as the integer nearest to 32768 x, limited to -32768..32767", () => {
  const cases = [
    [0, 0],
    [1 / 32768, 1],
    [-1 / 32768, -1],
    [1.4 / 32768, 1],
    [1.6 / 32768, 2],
    [-1.4 / 32768, -1],
    [-1.6 / 32768, -2],
    [0.25, 8192],
    [-0.5, -16384],
    [32767 / 32768, 32767],
    [1, 32767],
    [-1, -32768],
    [1.5, 32767],
    [-1.5, -32768],
  ];
  const processor = worklet("capture", WIRE);
  const heard = new Float32Array(4 * QUANTUM); // 512 samples: one packet and the start of the next
  cases.forEach(([x], i) => (heard[i] = x));
  capture(processor, heard);
  assert.equal(processor.posted.length, 1);
  assert.deepEqual([...processor.posted[0].subarray(0, cases.length)], cases.map(([, sample]) => sample));
});

test("capture: without a microphone there is no packet", () => {
  const processor = worklet("capture", 48000);
  for (let k = 0; k < 1000; k++) assert.equal(processor.process([[]]), true);
  assert.deepEqual(processor.posted, []);
});

test("playout: playback starts 60 ms after the first packet, and plays it sample for sample", () => {
  const processor = worklet("playout", WIRE);
  play(processor, 10);
  assert.deepEqual(played(processor), new Float32Array(10 * QUANTUM)); // nothing has come: silence
  processor.port.onmessage({ data: packet(0) });
  play(processor, 40); // 160 ms more
  const after = played(processor, 10);
  assert.deepEqual(after.subarray(0, 1440), new Float32Array(1440)); // 60 ms
  assert.deepEqual(after.subarray(1440, 1440 + FRAME), sound(0, FRAME));
  assert.deepEqual(after.subarray(1440 + FRAME), new Float32Array(30 * QUANTUM - 1440 - FRAME)); // the queue is dry
});

for (const [rate, samples] of [
  [48000, FRAME],
  [44100, FRAME],
  [48000, 3200], // an engine at 7.5 Hz
]) {
  test(`playout at ${rate} Hz, packets of ${samples} samples: resampled, with 60 ms in reserve`, () => {
    const processor = worklet("playout", rate);
    const level = Int16Array.from({ length: samples }, () => 16384);
    const perPacket = (samples * rate) / WIRE; // samples of the context that a packet lasts
    let calls = 0;
    for (let k = 0; k < 125; k++) {
      // The packets of ten seconds, each one when the audio of those before it has been handed to the browser.
      if (k) assert.equal(processor.waiting, 0.06 * rate + k * perPacket - calls * QUANTUM);
      processor.port.onmessage({ data: level });
      assert.ok(processor.waiting <= 0.24 * rate);
      calls = Math.floor(((k + 1) * perPacket) / QUANTUM);
      play(processor, calls);
    }
    const all = played(processor);
    const start = 0.06 * rate;
    assert.deepEqual(all.subarray(0, start), new Float32Array(start));
    const steady = all.subarray(start + 0.002 * rate); // past the 0.75 ms of the resampler and its onset
    assert.ok(steady.every((x) => Math.abs(x - 0.5) < 1e-4));
  });
}

test("playout: a packet that comes up to 58 ms late leaves no gap", () => {
  const processor = worklet("playout", WIRE);
  const late = [0, 11, 3, 0, 7, 11, 11, 0, 1, 10, 5, 0, 11, 2, 9, 0]; // calls of 5.33 ms that packet k is late by
  late.forEach((calls, k) => {
    play(processor, 15 * k + calls); // packet k is due 15 calls (80 ms) after packet k - 1
    processor.port.onmessage({ data: packet(k) });
    assert.ok(processor.waiting <= 0.24 * WIRE);
  });
  play(processor, 15 * late.length + 30);
  assert.deepEqual(played(processor).subarray(0, 1440), new Float32Array(1440));
  assert.deepEqual(played(processor).subarray(1440, 1440 + late.length * FRAME), sound(0, late.length * FRAME));
});

test("playout: of a burst of three packets, the newest and the 60 ms before it are kept", () => {
  const processor = worklet("playout", WIRE);
  processor.port.onmessage({ data: packet(0) });
  processor.port.onmessage({ data: packet(1) });
  assert.equal(processor.waiting, 1440 + 2 * FRAME); // 220 ms with the head start: they may wait
  processor.port.onmessage({ data: packet(2) }); // 300 ms would wait: more than 240 ms
  assert.equal(processor.waiting, 1440 + FRAME);
  play(processor, 30);
  assert.deepEqual(played(processor).subarray(0, 1440 + FRAME), sound(2 * FRAME - 1440, 1440 + FRAME));
});

test("playout: a relay whose clock runs ahead never has more than 240 ms waiting, and no less than 60 ms", () => {
  const processor = worklet("playout", WIRE);
  let drops = 0;
  for (let k = 0; k < 2250; k++) {
    // The packets of three minutes, one every 14 calls (74.7 ms) where its audio lasts 15: 7 % too fast, so each
    // packet finds 128 samples more than the one before it.
    if (k) assert.ok(processor.waiting >= 1440, `packet ${k} found ${processor.waiting} samples`);
    const before = processor.waiting;
    processor.port.onmessage({ data: packet(k) });
    assert.ok(processor.waiting <= 0.24 * WIRE);
    if (processor.waiting < before + FRAME) {
      assert.equal(processor.waiting, 1440 + FRAME);
      drops += 1;
    }
    play(processor, 14 * (k + 1));
  }
  // From 140 ms to more than 240 ms it takes 19 packets of 128 samples more (2400 samples are 18.75 of them).
  assert.equal(drops, Math.floor(2249 / 19));
});

test("playout: after a gap, playback starts 60 ms after the next packet again", () => {
  const processor = worklet("playout", WIRE);
  processor.port.onmessage({ data: packet(0) });
  play(processor, 60); // 320 ms: the packet is played and the queue is dry
  assert.equal(processor.waiting, 0);
  processor.port.onmessage({ data: packet(1) });
  play(processor, 90);
  assert.deepEqual(played(processor, 60).subarray(0, 1440), new Float32Array(1440));
  assert.deepEqual(played(processor, 60).subarray(1440, 1440 + FRAME), sound(FRAME, FRAME));
});

test("playout in measurement mode: one line per call, the frame and the peaks of the microphone and of the agent", () => {
  const processor = worklet("playout", WIRE, true);
  const mic = new Float32Array(QUANTUM);
  mic[5] = -0.25;
  const call = (frame, inputs) => {
    globalThis.currentFrame = frame;
    const output = new Float32Array(QUANTUM);
    processor.process(inputs, [[output]]);
    return output;
  };
  call(0, [[]]); // no microphone is connected yet
  processor.port.onmessage({ data: Int16Array.from({ length: PACKET }, () => -16384) });
  for (let k = 1; k <= 11; k++) assert.deepEqual(call(k * QUANTUM, [[mic]]), new Float32Array(QUANTUM));
  const first = call(12 * QUANTUM, [[mic]]); // the head start of 60 ms ends 32 samples into this call
  assert.deepEqual([...first.subarray(0, 34)], [...Array(32).fill(0), -0.5, -0.5]); // the microphone is not played
  call(13 * QUANTUM, [[mic]]);
  assert.deepEqual(processor.posted[0], [0, 0, 0]);
  assert.deepEqual(processor.posted.slice(1, 12), Array.from({ length: 11 }, (_, k) => [(k + 1) * QUANTUM, 0.25, 0]));
  assert.deepEqual(processor.posted.slice(12), [[12 * QUANTUM, 0.25, 0.5], [13 * QUANTUM, 0.25, 0.5]]);
});

test("playout outside measurement mode tells the page nothing", () => {
  const processor = worklet("playout", WIRE);
  processor.port.onmessage({ data: packet(0) });
  play(processor, 40);
  assert.deepEqual(processor.posted, []);
});
