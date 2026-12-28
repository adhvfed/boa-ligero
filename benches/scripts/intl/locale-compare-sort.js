const names = [
  "Anders", "Åsa", "Ærlig", "Øyvind", "Søndre", "Anne",
  "Örjan", "Álvaro", "Sophia", "Bård", "Łukasz", "Zulu",
];
const contacts = Array.from({ length: 1024 }, (_, i) => names[(i * 7) % names.length] + i);

function main() {
  const sorted = contacts.slice().sort((a, b) => a.localeCompare(b, "nb-NO"));
  if (sorted.length !== contacts.length || !sorted[0].startsWith("Álvaro")) {
    throw new Error("Incorrect contact order");
  }
}
