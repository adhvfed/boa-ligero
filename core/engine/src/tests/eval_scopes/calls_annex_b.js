// Function declarations in blocks (Annex B), with the same functions called with different `eval`s.
var out = [];
function t(name, f) { var r; try { r = String(f()); } catch (e) { r = e.name; } out.push(name + ': ' + r); }
function ab(code, after) { eval(code); return eval(after); }
t('BB1', () => ab("{ function blk() { return 1 } }", "blk()"));
t('BB2', () => ab("{ function blk() { return 2 } }", "blk()") + typeof globalThis.blk);
t('BB3', () => ab("", "typeof blk"));
t('BB4', () => ab("if (0) { function blk2() {} }", "typeof blk2"));
t('BB5', () => ab("if (0) { function blk2() {} }", "typeof blk2") + typeof globalThis.blk2);
t('BB6', () => ab("var blk3 = 5; if (0) { function blk3() {} }", "blk3"));
t('BB7', () => ab("var blk3 = 6; { function blk3() { return 7 } }", "typeof blk3"));
globalThis.RESULT = out.join('\n');
