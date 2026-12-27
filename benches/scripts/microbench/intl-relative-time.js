// Reuse one formatter as a list of timestamps is refreshed. Exercise both
// singular and plural spellings, and separate numeric and named forms.
const relative = new Intl.RelativeTimeFormat("en", { numeric: "auto" });

function main() {
  let length = 0;
  for (let i = 0; i < 50; ++i) {
    length += relative.format(-i, "minutes").length;
    length += relative.format(i, "hour").length;
  }
  const parts = relative.formatToParts(-2, "minute");
  if (parts[0].value !== "2" || parts[0].unit !== "minute" ||
      relative.format(-1, "day") !== "yesterday") {
    throw new Error("incorrect relative time");
  }
  return length;
}
