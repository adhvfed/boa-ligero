// Scan an array-like object with contiguous read-only indexed properties.
// Boa stores these values in dense read-only storage. This models a manual
// indexOf call on a Web IDL collection such as NodeList.

const SIZE = 100;
const RUNS = 5_000;
const list = { length: SIZE };
for (let i = 0; i < SIZE; i++) {
  Object.defineProperty(list, i, {
    value: { index: i },
    enumerable: true,
    configurable: true,
  });
}
const needle = list[50];
const { indexOf } = Array.prototype;

function main() {
  let result = -1;
  for (let i = 0; i < RUNS; i++) {
    result = indexOf.call(list, needle);
  }
  return result;
}
