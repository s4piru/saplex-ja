/** Tests of the resampler of the worklets (web/site/resampler.js): the microphone at 48 or 44.1 kHz to the 24 kHz
 * of the wire, and the wire back to the loudspeaker. */

import assert from "node:assert/strict";
import test from "node:test";

import { Resampler } from "../../web/site/resampler.js";

const WIRE = 24000;
const DEVICES = [48000, 44100];
const PAIRS = DEVICES.flatMap((device) => [
  [device, WIRE],
  [WIRE, device],
]);
const QUANTUM = 128; // samples that a worklet gets per call
const FRAME = 1920; // samples of an agent packet

/** A generator of numbers in [0, 1) from a seed (mulberry32): the tests are the same on every run. */
function random(seed) {
  return () => {
    seed = (seed + 0x6d2b79f5) | 0;
    let t = Math.imul(seed ^ (seed >>> 15), 1 | seed);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

const sine = (hz, rate, samples) => Float32Array.from({ length: samples }, (_, i) => Math.sin((2 * Math.PI * hz * i) / rate));

/** Resample `input` in calls of `size()` samples each and return the output of every call. */
function calls(resampler, input, size) {
  const outputs = [];
  for (let at = 0; at < input.length; ) {
    const n = Math.min(size(), input.length - at);
    outputs.push(resampler.process(input.slice(at, at + n)));
    at += n;
  }
  return outputs;
}

const joined = (outputs) => Float32Array.from(outputs.flatMap((output) => [...output]));

const decibels = (ratio) => 20 * Math.log10(ratio);

for (const [inRate, outRate] of PAIRS) {
  const name = `${inRate} Hz to ${outRate} Hz`;
  const size = inRate === WIRE ? FRAME : QUANTUM; // how the audio arrives: a packet of the relay, a call of the browser

  test(`${name}: one minute in is one minute out, to the sample, and no call is ahead or behind`, () => {
    const resampler = new Resampler(inRate, outRate);
    let fed = 0;
    let got = 0;
    for (const output of calls(resampler, new Float32Array(60 * inRate), () => size)) {
      fed = Math.min(fed + size, 60 * inRate);
      got += output.length;
      assert.equal(got, Math.ceil((fed * outRate) / inRate)); // the products are whole numbers below 2**53: exact
    }
    assert.equal(fed, 60 * inRate);
    assert.equal(got, 60 * outRate);
  });

  test(`${name}: the filter goes on across calls, so the cuts between them leave no trace`, () => {
    const noise = Float32Array.from({ length: inRate }, random(1));
    const whole = new Resampler(inRate, outRate).process(noise);
    assert.equal(whole.length, outRate);
    assert.deepEqual(joined(calls(new Resampler(inRate, outRate), noise, () => size)), whole);
    const sizes = random(2);
    assert.deepEqual(joined(calls(new Resampler(inRate, outRate), noise, () => Math.floor(4096 * sizes()))), whole);
  });

  for (const hz of [50, 440, 1000, 4000, 8000]) {
    test(`${name}: a tone of ${hz} Hz comes out as it went in, 0.75 ms later`, () => {
      const resampler = new Resampler(inRate, outRate);
      const output = joined(calls(resampler, sine(hz, inRate, inRate), () => size));
      const delay = resampler.taps / 2 / inRate; // seconds: the centre of the filter
      assert.ok(Math.abs(delay - 0.00075) < 2e-6, `the delay is ${delay} s`);
      let worst = 0;
      for (let k = 2 * resampler.taps; k < output.length; k++) {
        worst = Math.max(worst, Math.abs(output[k] - Math.sin(2 * Math.PI * hz * (k / outRate - delay))));
      }
      assert.ok(decibels(worst) < -85, `the largest error is ${decibels(worst).toFixed(1)} dB of full scale`);
    });
  }
}

for (const device of DEVICES) {
  for (const hz of [13000, 14000, 16000, 20000]) {
    test(`${device} Hz to ${WIRE} Hz: a tone of ${hz} Hz, above what 24 kHz carries, is removed and not folded back`, () => {
      const resampler = new Resampler(device, WIRE);
      const output = resampler.process(sine(hz, device, device)).subarray(2 * resampler.taps); // past its onset
      const left = decibels(Math.sqrt((2 * output.reduce((sum, x) => sum + x * x, 0)) / output.length));
      assert.ok(left < -85, `${left.toFixed(1)} dB of the tone is left`);
    });
  }
}

test("equal rates: the samples pass untouched", () => {
  const input = Float32Array.from({ length: QUANTUM }, random(3));
  assert.equal(new Resampler(WIRE, WIRE).process(input), input);
});
