// Sum Int32Array elements with signed 32-bit arithmetic.

const SIZE = 10_000;
const values = new Int32Array(SIZE);
for (let i = 0; i < SIZE; i++) values[i] = i;

const RUNS = 100;

function main() {
  let total = 0;
  for (let r = 0; r < RUNS; r++) {
    let sum = 0;
    for (let i = 0; i < SIZE; i++) {
      sum = (sum + values[i]) | 0;
    }
    total = (total + sum) | 0;
  }
  return total;
}
