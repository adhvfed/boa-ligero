// Measure both halves of a splice: copying the removed elements into a
// new array and moving the remaining elements within the original array.
const source = Array.from({ length: 4096 }, (_, i) => i);

function main() {
  const values = source.slice();
  const removed = values.splice(100, 3600, 10000, 10001);
  if (removed.length !== 3600 || removed[0] !== 100 || removed[3599] !== 3699 ||
      values.length !== 498 || values[99] !== 99 || values[100] !== 10000 ||
      values[102] !== 3700 || values[497] !== 4095) {
    throw new Error("incorrect splice");
  }
  return values[497] + removed[3599];
}
