// Search both ends of packed integer and floating-point arrays. Alternate
// misses with late hits and consume the result of every lookup.
const integers = [];
const doubles = [];
for (let i = 0; i < 4096; i++) {
  integers.push(i);
  doubles.push(i + 0.5);
}

function main() {
  let checksum = 0;
  for (let i = 0; i < 128; i++) {
    const offset = i & 31;
    const high = 4080 + offset;
    const low = offset - 16;
    checksum += integers.indexOf(high);
    checksum += integers.lastIndexOf(low);
    checksum += integers.includes(high) ? 1 : 0;
    checksum += doubles.indexOf(high + 0.5);
    checksum += doubles.lastIndexOf(low + 0.5);
    checksum += doubles.includes(high + 0.5) ? 1 : 0;
  }
  return checksum;
}
