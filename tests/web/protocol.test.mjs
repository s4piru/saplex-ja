/** Tests of wire protocol v2 on the side of the browser (web/site/protocol.js), against the vectors that the relay
 * is tested with (tests/serve/test_protocol.py). */

import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import test from "node:test";

import { AGENT, END, MIC, MIC_SAMPLES, SAMPLE_RATE, hello, packAudio, unpackAudio } from "../../web/site/protocol.js";

const VECTORS = JSON.parse(readFileSync(new URL("../serve/protocol_vectors.json", import.meta.url), "utf8"));

const hex = (buffer) => Buffer.from(buffer).toString("hex");
const bytes = (text) => Uint8Array.from(Buffer.from(text, "hex")).buffer;

test("the kinds are those of spec 07", () => {
  assert.deepEqual({ mic: MIC, agent: AGENT }, VECTORS.kinds);
  assert.deepEqual(VECTORS.kinds, { mic: 1, agent: 2 });
});

for (const vector of VECTORS.audio) {
  test(`the audio packet ${vector.hex.slice(0, 8)}-${vector.seq} is packed and unpacked as the vectors say`, () => {
    const samples = Int16Array.from(vector.samples);
    assert.equal(hex(packAudio(vector.kind, vector.seq, vector.first_sample, samples)), vector.hex);
    const { pcm, ...header } = unpackAudio(bytes(vector.hex));
    assert.deepEqual(header, { kind: vector.kind, seq: vector.seq, firstSample: vector.first_sample });
    assert.ok(pcm instanceof Int16Array);
    assert.deepEqual(pcm, samples);
  });
}

test("the header has 16 bytes and a mic packet 976: 20 ms at 24 kHz", () => {
  const packet = packAudio(MIC, 0, 0, new Int16Array(MIC_SAMPLES));
  assert.deepEqual([packet.byteLength, packet.byteLength - 2 * MIC_SAMPLES], [976, 16]);
  assert.equal(MIC_SAMPLES / SAMPLE_RATE, 0.02);
});

test("a packet of a three-minute session survives the round trip", () => {
  const last = (180 * SAMPLE_RATE) / MIC_SAMPLES - 1; // the last mic packet before the cap
  const samples = Int16Array.from({ length: MIC_SAMPLES }, (_, i) => ((i * 7919) % 65536) - 32768);
  const { pcm, ...header } = unpackAudio(packAudio(MIC, last, last * MIC_SAMPLES, samples));
  assert.deepEqual(header, { kind: MIC, seq: 8999, firstSample: 4319520 });
  assert.deepEqual(pcm, samples);
});

for (const vector of VECTORS.malformed_audio) {
  test(`a malformed audio packet is refused: ${vector.why}`, () => {
    assert.throws(() => unpackAudio(bytes(vector.hex)), RangeError);
  });
}

test("the control messages of a client are those of the shared vectors, key for key", () => {
  const [on, off, endVector] = VECTORS.client_control;
  assert.deepEqual(JSON.parse(hello(on.ticket, true)), on);
  assert.deepEqual(JSON.parse(hello(off.ticket, false)), off);
  assert.deepEqual(JSON.parse(hello(off.ticket)), off); // a page that offers no choice says no head
  assert.deepEqual(JSON.parse(END), endVector);
  assert.equal(VECTORS.client_control.length, 3);
});
