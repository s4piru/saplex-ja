/** Wire protocol v2 between the browser and the relay (docs/spec/07-serving.md, section "Wire protocol v2"): the
 * side of the browser. `saplex.serve.protocol` is the side of the relay, and both are tested against
 * tests/serve/protocol_vectors.json. */

export const VERSION = 2; // 2: `hello` carries the visitor's choice of the head
export const MIC = 1; // kind of an audio packet: uplink
export const AGENT = 2; // kind of an audio packet: downlink
export const SAMPLE_RATE = 24000; // Hz, mono
export const MIC_SAMPLES = 480; // samples of every uplink packet: 20 ms

const HEADER_BYTES = 16; // little-endian: version u8, kind u8, flags u16, seq u32, first_sample u64

/** Return one binary message, an ArrayBuffer: the header, then the Int16Array `pcm` as PCM16LE. */
export function packAudio(kind, seq, firstSample, pcm) {
  const view = new DataView(new ArrayBuffer(HEADER_BYTES + 2 * pcm.length));
  view.setUint8(0, VERSION);
  view.setUint8(1, kind);
  view.setUint32(4, seq, true);
  view.setBigUint64(8, BigInt(firstSample), true);
  pcm.forEach((sample, i) => view.setInt16(HEADER_BYTES + 2 * i, sample, true));
  return view.buffer;
}

/** Return `{kind, seq, firstSample, pcm}` of a binary message (an ArrayBuffer), or throw RangeError if it is
 * malformed. `pcm` is an Int16Array of its own. */
export function unpackAudio(data) {
  if (data.byteLength < HEADER_BYTES || data.byteLength % 2) {
    throw new RangeError(`an audio packet is a 16-byte header and whole samples, got ${data.byteLength} bytes`);
  }
  const view = new DataView(data);
  const [version, kind, flags] = [view.getUint8(0), view.getUint8(1), view.getUint16(2, true)];
  if (version !== VERSION || flags !== 0 || (kind !== MIC && kind !== AGENT)) {
    throw new RangeError(`not a header of version ${VERSION}: version ${version}, kind ${kind}, flags ${flags}`);
  }
  const pcm = Int16Array.from({ length: (data.byteLength - HEADER_BYTES) / 2 }, (_, i) =>
    view.getInt16(HEADER_BYTES + 2 * i, true),
  );
  return { kind, seq: view.getUint32(4, true), firstSample: Number(view.getBigUint64(8, true)), pcm };
}

/** Return the text message `hello`: the first message of a connection, which hands the ticket to the relay and
 * says whether the visitor chose the head, for the whole conversation. */
export const hello = (ticket, head = false) => JSON.stringify({ type: "hello", v: VERSION, ticket, head });

/** The text message `end`: the visitor ends the session. */
export const END = JSON.stringify({ type: "end" });
