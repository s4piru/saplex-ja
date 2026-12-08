/** The microphone of the page: an AudioWorklet that cuts what the browser captures into the mic packets of wire
 * protocol v1 (docs/spec/07-serving.md), 480 samples of PCM16 at 24 kHz, and hands each one to the page as soon as
 * it is full. Whether a packet leaves the device is for the page to decide. */

import { MIC_SAMPLES, SAMPLE_RATE } from "./protocol.js";
import { Resampler } from "./resampler.js";

class Capture extends AudioWorkletProcessor {
  constructor() {
    super();
    this.resampler = new Resampler(sampleRate, SAMPLE_RATE);
    this.packet = new Int16Array(MIC_SAMPLES);
    this.filled = 0; // samples of the packet that are there
  }

  process(inputs) {
    const input = inputs[0][0]; // the first channel; there is none while no microphone is connected
    if (input) {
      for (const sample of this.resampler.process(input)) {
        // Spec 07: the integer nearest to 32768 x, limited to -32768..32767.
        this.packet[this.filled++] = Math.max(-32768, Math.min(32767, Math.round(32768 * sample)));
        if (this.filled === MIC_SAMPLES) {
          this.port.postMessage(this.packet); // the page gets a copy
          this.filled = 0;
        }
      }
    }
    return true;
  }
}

registerProcessor("capture", Capture);
