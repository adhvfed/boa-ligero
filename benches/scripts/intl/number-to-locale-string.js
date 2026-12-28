function main() {
  let length = 0;
  for (let i = 0; i < 2000; i++) {
    length += (1312.3 + i).toLocaleString("de-DE").length;
  }
  if (length !== 14000) throw new Error("Incorrect formatted length");
}
