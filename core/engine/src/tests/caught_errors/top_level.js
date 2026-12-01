// The `try` statements are in the script itself, whose frame stays until the script ends.
function fail() { throw "failed"; }
function use(...args) { return args.join(); }
var caught = 0;
for (var i = 0; i < 20000; i++) { try { fail(); } catch (e) { caught++; } }
for (var i = 0; i < 20000; i++) { try { use(1, 2, fail()); } catch (e) { caught++; } }
for (var i = 0; i < 20000; i++) { l: try { use(1, 2, null.x); } finally { caught++; break l; } }
globalThis.RESULT = String(Math.max(caught, 1)) + use(1, 2);
