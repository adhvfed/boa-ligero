const paragraphs = [
  "Plain text and search ",
  "The café near the station ",
  "Devanagari देवनागरी ",
  "An emoji 😊 and İstanbul ",
  "A\u030angstro\u0308m or Ångström ",
].map(text => text.repeat(150));

function main() {
  let matched = 0;
  for (let i = 0; i < 500; i++) {
    if (paragraphs[i % paragraphs.length].normalize().includes("Ångström")) matched++;
  }
  if (matched !== 100) throw new Error("Incorrect match count");
}
