// Group equal fixed-size records that a WebAssembly module wrote as 32-bit words. The loop reads
// an Int32Array through cursors that it computes from the elements themselves.

const RECORDS = 33_000;
const PARTS = 3;
const STRIDE = PARTS + 3;
const words = new Int32Array(1 + RECORDS * STRIDE);
words[0] = RECORDS;
for (let r = 0; r < RECORDS; r++) words.set([0, 640, PARTS, 100, 200, 300], 1 + r * STRIDE);

function main() {
  const runs = [];
  let cursor = 1;
  let previous = 0;
  for (let i = 0; i < words[0]; i++) {
    const start = cursor;
    const stock = words[cursor++];
    const leftover = words[cursor++];
    const count = words[cursor++];
    const end = cursor + count;
    let j = 0;
    if (previous) {
      while (j < count + 3 && words[previous + j] === words[start + j]) j++;
    }
    if (j === count + 3) {
      runs[runs.length - 1].count++;
    } else {
      const parts = new Array(count);
      for (let k = 0; k < count; k++) parts[k] = words[cursor + k];
      runs.push({ stock, leftover: leftover / 320, parts, count: 1 });
      previous = start;
    }
    cursor = end;
  }
  return runs.length + runs[0].count;
}
