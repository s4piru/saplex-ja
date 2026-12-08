/** The loudspeaker of the page: an AudioWorklet that plays the agent packets of wire protocol v1
 * (docs/spec/07-serving.md), which the page hands over as Int16Arrays of PCM at 24 kHz.
 *
 * Between 60 and 240 ms of audio wait to be played. Playback starts 60 ms after a packet finds the queue empty,
 * so a packet may come up to 60 ms late before a gap is heard. When more than 240 ms wait (the network delivered
 * a burst, or the clock of the relay runs ahead of the loudspeaker), the oldest audio is dropped until the newest
 * packet is 60 ms away again.
 *
 * In measurement mode (web/site/measure.js) the worklet has the microphone as its input, plays none of it, and tells
 * the page one line per call: the frame of the AudioContext at which the call begins, and the peaks of the
 * microphone and of what it plays in that call. */

import { SAMPLE_RATE } from "./protocol.js";
import { Resampler } from "./resampler.js";

const MIN_S = 0.06;
const MAX_S = 0.24;

const peak = (samples = []) => samples.reduce((max, sample) => Math.max(max, Math.abs(sample)), 0);

class Playout extends AudioWorkletProcessor {
  constructor(options) {
    super();
    this.measure = options.processorOptions.measure;
    this.resampler = new Resampler(SAMPLE_RATE, sampleRate);
    this.min = Math.round(MIN_S * sampleRate);
    this.max = Math.round(MAX_S * sampleRate);
    this.chunks = []; // audio that waits, at the rate of the context, oldest first
    this.offset = 0; // samples of the first chunk that are gone
    this.waiting = 0; // samples that wait in `chunks`
    this.port.onmessage = (event) => this.push(event.data);
  }

  push(pcm) {
    const chunk = this.resampler.process(Float32Array.from(pcm, (sample) => sample / 32768));
    if (!this.waiting) this.add(new Float32Array(this.min)); // silence: the head start of the queue
    this.add(chunk);
    if (this.waiting > this.max) this.take(this.waiting - this.min - chunk.length);
  }

  add(chunk) {
    this.chunks.push(chunk);
    this.waiting += chunk.length;
  }

  /** Take the oldest `count` samples out of the queue, into `output` if there is one. */
  take(count, output) {
    for (let taken = 0; taken < count; ) {
      const chunk = this.chunks[0];
      const n = Math.min(count - taken, chunk.length - this.offset);
      output?.set(chunk.subarray(this.offset, this.offset + n), taken);
      taken += n;
      this.offset += n;
      if (this.offset === chunk.length) {
        this.chunks.shift();
        this.offset = 0;
      }
    }
    this.waiting -= count;
  }

  process(inputs, outputs) {
    const output = outputs[0][0];
    this.take(Math.min(output.length, this.waiting), output); // what the queue cannot fill stays silent
    if (this.measure) this.port.postMessage([currentFrame, peak(inputs[0][0]), peak(output)]);
    return true;
  }
}

registerProcessor("playout", Playout);
