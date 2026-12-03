/** Sample-rate conversion for the worklets: a windowed sinc, tabulated for every phase that the two rates have.
 *
 * The rates are in a ratio of whole numbers (44 100 : 24 000 is 147 : 80), so the place of every output sample
 * is counted in whole steps and no rounding adds up: `n` samples in give `n * outRate / inRate` samples out, to
 * the sample, however the input is cut into calls. */

const ZEROS = 16; // zero crossings of the sinc on each side of its centre
const BETA = 9; // shape of the Kaiser window that ends the sinc
const ROLLOFF = 0.9; // the cutoff, as a share of the Nyquist frequency of the lower rate

const gcd = (a, b) => (b ? gcd(b, a % b) : a);

/** The modified Bessel function I0, by its power series. */
function bessel(x) {
  let sum = 1;
  for (let k = 1, term = 1; term > 1e-12 * sum; k++) {
    term *= (x / (2 * k)) ** 2;
    sum += term;
  }
  return sum;
}

export class Resampler {
  constructor(inRate, outRate) {
    const common = gcd(inRate, outRate);
    this.up = outRate / common; // an input sample is `up` steps long, an output sample `down` steps
    this.down = inRate / common;
    const cutoff = ROLLOFF * Math.min(1, outRate / inRate); // as a share of the Nyquist frequency of the input
    const half = Math.ceil(ZEROS / cutoff); // input samples on each side of the centre: the delay of the filter
    this.taps = 2 * half;
    this.table = new Float32Array(this.up * this.taps); // one row of `taps` weights per phase, oldest sample first
    for (let phase = 0; phase < this.up; phase++) {
      const row = this.table.subarray(phase * this.taps, (phase + 1) * this.taps);
      let sum = 0;
      for (let m = 0; m < this.taps; m++) {
        const u = phase / this.up + this.taps - 1 - m - half; // input samples from the centre of the sinc
        const x = Math.PI * cutoff * u;
        row[m] = (x ? Math.sin(x) / x : 1) * bessel(BETA * Math.sqrt(1 - (u / half) ** 2));
        sum += row[m];
      }
      for (let m = 0; m < this.taps; m++) row[m] /= sum; // every phase passes a constant unchanged
    }
    this.buffer = new Float32Array(this.taps - 1); // the state: the last `taps - 1` input samples, then the call's
    this.next = 0; // steps from the first sample of the next call to the next output sample
  }

  /** Return the output samples that the Float32Array `input` completes; the filter goes on where it stopped. */
  process(input) {
    const { up, down, taps, table } = this;
    if (up === down) return input;
    const n = input.length;
    if (this.buffer.length < taps - 1 + n) {
      const longer = new Float32Array(taps - 1 + n);
      longer.set(this.buffer.subarray(0, taps - 1));
      this.buffer = longer;
    }
    const buffer = this.buffer;
    buffer.set(input, taps - 1);
    const output = new Float32Array(Math.max(0, Math.ceil((n * up - this.next) / down)));
    for (let k = 0; k < output.length; k++, this.next += down) {
      const first = Math.floor(this.next / up);
      const row = (this.next % up) * taps;
      let sum = 0;
      for (let m = 0; m < taps; m++) sum += buffer[first + m] * table[row + m];
      output[k] = sum;
    }
    this.next -= n * up;
    buffer.copyWithin(0, n, n + taps - 1);
    return output;
  }
}
