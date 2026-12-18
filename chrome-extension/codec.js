// Alien Alphabet codec — mirrors alien.py exactly.
// Wrapped in a guard so re-injection never redeclares anything.

if (typeof window.__gibbermaCodecLoaded === "undefined") {
  window.__gibbermaCodecLoaded = true;

  window.__GIBBERMA_GLYPH_ROWS = [
    ["e","\uE00B"], ["t","\uE00C"], ["a","\uE00D"], ["o","\uE00E"], ["i","\uE00F"],
    ["n","\uE010"], ["s","\uE011"], ["h","\uE012"], ["r","\uE013"], ["d","\uE014"],
    ["l","\uE015"], ["c","\uE016"], ["u","\uE017"], ["m","\uE018"], ["w","\uE019"],
    ["f","\uE01A"], ["g","\uE01B"], ["y","\uE01C"], ["p","\uE01D"], ["b","\uE01E"],
    ["v","\uE01F"], ["k","\uE020"], ["j","\uE021"], ["x","\uE022"], ["q","\uE023"],
    ["z","\uE024"],
    // ligatures — longest first for greedy match
    ["tion","\uE042"], ["ing","\uE026"], ["igh","\uE043"], ["ous","\uE044"],
    ["th","\uE025"],  ["sh","\uE027"], ["ch","\uE028"], ["er","\uE029"],
    ["ee","\uE02A"],  ["oo","\uE02B"], ["ou","\uE02C"], ["ng","\uE02D"],
    ["ck","\uE02E"],  ["ar","\uE02F"], ["or","\uE030"], ["ea","\uE031"],
    ["ai","\uE032"],  ["ay","\uE033"], ["ow","\uE034"], ["oi","\uE035"],
    ["oy","\uE036"],  ["ie","\uE037"], ["au","\uE038"], ["aw","\uE039"],
    ["ew","\uE03A"],  ["ph","\uE03B"], ["wh","\uE03C"], ["gh","\uE03D"],
    ["kn","\uE03E"],  ["ir","\uE03F"], ["ur","\uE040"], ["ed","\uE041"],
    ["ly","\uE043"],  ["qu","\uE045"],
    // digits
    ["0","\uE047"], ["1","\uE048"], ["2","\uE049"], ["3","\uE04A"], ["4","\uE04B"],
    ["5","\uE04C"], ["6","\uE04D"], ["7","\uE04E"], ["8","\uE04F"], ["9","\uE050"],
  ];

  window.__GIBBERMA_LIGATURES = window.__GIBBERMA_GLYPH_ROWS
    .filter(([lat]) => lat.length > 1 && /^[a-z]+$/.test(lat))
    .sort((a, b) => b[0].length - a[0].length || a[0].localeCompare(b[0]));

  window.__GIBBERMA_SINGLE = Object.fromEntries(
    window.__GIBBERMA_GLYPH_ROWS.filter(([lat]) => lat.length === 1)
  );

  const _PUNCT = {
    " ":" ", ".":".", ",":","  , ":":":", "!":"!", "?":"?", "-":"-", "'":"'"
  };

  const _TRANSLATIONS = {
    "\u2018":"'","\u2019":"'","\u201A":"'","\u201B":"'",
    "\u201C":"'","\u201D":"'","\u201E":"'","\u201F":"'",
    "\u2013":"-","\u2014":"-","\u2015":"-","\u2212":"-",
    "\u2026":"...","\u00A0":" ","\u202F":" ","\u2009":" ",
    "\u00AD":"","\"":"'",";":","
  };

  const _WORD_REPL = {
    "%":" percent ","$":" dollars ","&":" and ","+":" plus ",
    "=":" equals ","@":" at ","#":" number ","*":" ","_":" ","/":" ","\\":" ",
    "|":" ","(":" ",")":" ","[":" ","]":" ","{":" ","}":" ","<":" ",">":" ",
    "~":" ","^":" ","`":" "
  };

  window.textToPua = function textToPua(text) {
    // Normalize
    for (const [from, to] of Object.entries(_TRANSLATIONS)) {
      text = text.split(from).join(to);
    }
    text = text.normalize("NFKD").replace(/[\u0300-\u036f]/g, "");
    text = text.toLowerCase();
    for (const [from, to] of Object.entries(_WORD_REPL)) {
      text = text.split(from).join(to);
    }

    // Encode
    let result = "";
    let i = 0;
    const ligs = window.__GIBBERMA_LIGATURES;
    const single = window.__GIBBERMA_SINGLE;
    while (i < text.length) {
      const ch = text[i];
      if (ch === "\n") { result += "\n"; i++; continue; }
      let matched = false;
      for (const [lat, pua] of ligs) {
        if (text.startsWith(lat, i)) {
          result += pua; i += lat.length; matched = true; break;
        }
      }
      if (matched) continue;
      if (single[ch]) { result += single[ch]; i++; continue; }
      if (_PUNCT[ch] !== undefined) { result += _PUNCT[ch]; i++; continue; }
      result += " "; i++;
    }
    return result;
  };
}
