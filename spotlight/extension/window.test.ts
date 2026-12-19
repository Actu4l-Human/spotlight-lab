import assert from "node:assert/strict";
import { test } from "node:test";
import { selectWindow } from "./window";

test("table matches keep title, columns, alignment rule and empty cells within budget", () => {
	const header = "### Costs\n\n| Name | Owner | Cost |\n| :--- | --- | ---: |";
	const filler = "| ordinary | somebody | 45 |\n".repeat(40);
	const text = `start\n${header}\n${filler}| needle |       | 99 |\n${filler}end`;
	const cut = selectWindow(text, { tool: "read", intent: "needle", budget: 230, lineCap: 400, minSavingChars: 200, footer: "[cut: path]" });
	assert.ok(cut && cut.text.length <= 230);
	assert.ok(cut.text.includes(header));
	assert.ok(cut.text.includes("| needle |       | 99 |"));
	assert.equal(cut.text.split("| Name |").length, 2);
});

test("nested grep headings retain every ancestor of the selected match", () => {
	const filler = Array.from({length: 60}, (_, i) => `*${i+1}| ordinary match`).join("\n");
	const text = `# first.ts\n${filler}\n# src/\n## tools/\n### native/\n#### chosen.ts\n*10| needle\n# last.ts\n${filler}`;
	const result = selectWindow(text, { tool: "grep", intent: "needle", budget: 350, minSavingChars: 200, lineCap: 400, footer: "[cut: path]" });
	assert.ok(result?.text.includes("# src/\n## tools/\n### native/\n#### chosen.ts\n*10| needle"));
});

const footer = "[cut: C:/private recovery/result.log]";
const bash = { tool: "bash", budget: 260, lineCap: 400, minSavingChars: 50, footer, intent: "" };
const filler = (count: number) => Array.from({ length: count }, (_, i) => `hay ${i + 1} ${"x".repeat(46)}`);

test("grep keeps the directory, file heading and source match in received order", () => {
	const input = ["# src/", "## first.ts", "*7| first", ...filler(16).map((line, i) => `${i + 8}| ${line}`),
		"## target.ts", "899| const previous = true;", "*900| const quasar = retry();", "901| return quasar;",
		...filler(16).map((line, i) => `${i + 902}| ${line}`), "## last.ts", "*1000| tail"].join("\n");
	const result = selectWindow(input, { ...bash, tool: "grep", budget: 235, intent: "quasar retry" });
	assert.ok(result);
	assert.match(result.text, /^# src\/\n## first\.ts\n\*7\| first\n/);
	assert.match(result.text, /## target\.ts\n(?:… \[\d+-\d+\]\n)?899\| const previous = true;\n\*900\| const quasar = retry\(\);\n901\| return quasar;/);
	assert.match(result.text, /## last\.ts\n\*1000\| tail\n/);
	assert.ok(result.retained.some(([from, to]) => from <= 22 && 22 <= to));
	assert.ok(result.omitted.every(([from, to]) => 1 <= from && to <= input.split("\n").length));
	assert.ok(result.text.length <= 235);
});

test("standalone grep preserves Windows paths and does not invent source offsets", () => {
	const lines = filler(48).map((line, i) => `src/a.ts:${i + 1}:${line}`);
	lines[20] = "C:\\source files\\client.ts:900:const quasar = 1;";
	const result = selectWindow(lines.join("\n"), { ...bash, tool: "grep", intent: "quasar" });
	assert.ok(result);
	assert.ok(result.text.includes(lines[20]));
	assert.ok(result.retained.some(([from, to]) => from <= 21 && 21 <= to));
	assert.ok(!result.text.includes("client.ts:21:"));
});

test("known single-file grep accepts native numbered rows and separators", () => {
	const input = ["*6| first", ...filler(16).map((line, i) => `${i + 7}| ${line}`), "...", "*90| quasar", "91| neighbor",
		...filler(16).map((line, i) => `${i + 92}| ${line}`), "...", "*220| last"].join("\n");
	const result = selectWindow(input, { ...bash, tool: "grep", singleFile: true, intent: "quasar" });
	assert.ok(result);
	assert.match(result.text, /\n\*90\| quasar\n91\| neighbor\n/);
	assert.ok(result.text.endsWith(`*220| last\n${footer}`));
});

test("grep fails open on unattributed rows or pre-shaped results", () => {
	const own = filler(12).map((entry, i) => `a.ts:${i + 1}:${entry}`);
	const options = { ...bash, tool: "grep" };
	assert.equal(selectWindow(["*12| unlabelled", ...own].join("\n"), options), undefined);
	assert.equal(selectWindow(["# dir/", "## file", "unattributed body", ...own].join("\n"), options), undefined);
	assert.equal(selectWindow(["# dir/", "## file", "*12| own body", ...own].join("\n"), options), undefined);
	assert.equal(selectWindow([...own, "… [lines 50-80]"].join("\n"), options), undefined);
});

test("grep can find a grouped match using only the filename in its intent", () => {
	const matches = filler(20).map((line, i) => `*${i + 3}| ${line}`);
	const input = ["# src/", "## first.ts", "*1| first", ...matches, "## quasar.ts", "*400| serial check", "## last.ts",
		...matches, "*800| last"].join("\n");
	const result = selectWindow(input, { ...bash, tool: "grep", intent: "quasar.ts", budget: 160 });
	assert.ok(result);
	assert.match(result.text, /## quasar\.ts\n\*400\| serial check/);
});

test("rare intent words select a read passage and its preceding signature, unlike the fixed window", () => {
	const input = ["head", ...filler(15), "function dispatch()", "{", "  return quasar(hay);", "}", ...filler(20), "tail"]
		.map((line, i) => `${i + 1}#ab|${line}`).join("\n");
	const options = { ...bash, tool: "read", budget: 190, intent: "hay quasar" };
	const selected = selectWindow(input, options);
	assert.ok(selected);
	assert.match(selected.text, /17#ab\|function dispatch\(\)\n18#ab\|\{\n19#ab\|  return quasar\(hay\);\n20#ab\|\}/);
	const fixed = selectWindow(input, { ...options, lexical: false });
	assert.ok(fixed);
	assert.ok(!fixed.text.includes("quasar"));
	assert.match(fixed.text, /^1#ab\|head\n/);
	assert.ok(fixed.text.endsWith(`41#ab|tail\n${footer}`));
});

test("bash protects diagnostics and the last non-empty command line, even if seen", () => {
	const lines = ["initializing", ...filler(10), "src/check.ts:30:4: error TS1200: missing delimiter",
		...filler(12), "not ok 2 - parses returned content", ...filler(15), "Done", ""];
	const result = selectWindow(lines.join("\n"), { ...bash, budget: 240, seen: () => true });
	assert.ok(result);
	assert.match(result.text, /src\/check\.ts:30:4: error TS1200: missing delimiter/);
	assert.ok(result.text.includes("not ok 2 - parses returned content"));
	assert.ok(result.text.endsWith(`Done\n${footer}`));
	assert.deepEqual(result.collapsed, [[2, 11], [13, 24], [26, 40]]);
	assert.deepEqual(result.omitted, result.collapsed);
});

test("collapse queries original CRLF lines by coordinate, not identical text alone", () => {
	const duplicate = "same text with unrelated provenance ".repeat(5);
	const lines = ["head", duplicate, duplicate, duplicate, "tail"];
	const result = selectWindow(`${lines.join("\r\n")}\r\n`, {
		...bash, budget: 320, seen: (line, text) => (line === 2 || line === 3) && text === duplicate,
	});
	assert.deepEqual(result, {
		text: `head\r\n↺ :2-3\r\n${duplicate}\r\ntail\r\n${footer}`,
		retained: [[1, 1], [4, 5]], omitted: [[2, 3]], clipped: [], collapsed: [[2, 3]],
	});
});

test("cap-only cuts record the clipped row as retained and never emit half an emoji", () => {
	const input = `${"a".repeat(279)}😀${"z".repeat(440)}`;
	const result = selectWindow(input, { ...bash, budget: 400, tool: "read" });
	assert.ok(result);
	assert.match(result.text, /^a{279} … \[line clipped\]\n/);
	assert.ok(result.text.endsWith(footer));
	assert.deepEqual(result.retained, [[1, 1]]);
	assert.deepEqual(result.clipped, [1]);
	assert.deepEqual(result.omitted, []);
});

test("mandatory rows, range markers, separators and footer count toward both limits", () => {
	const emptyWindow = `head\n… [2-11]\ntail\n${footer}`;
	const input = ["head", ...filler(10), "tail"].join("\n");
	assert.equal(selectWindow(input, { ...bash, budget: emptyWindow.length - 1 }), undefined);
	const edge = selectWindow(input, { ...bash, budget: emptyWindow.length, minSavingChars: input.length - emptyWindow.length });
	assert.deepEqual(edge, { text: emptyWindow, retained: [[1, 1], [12, 12]], omitted: [[2, 11]], clipped: [], collapsed: [] });
	assert.equal(selectWindow(input, { ...bash, budget: emptyWindow.length, minSavingChars: input.length - emptyWindow.length + 1 }), undefined);
	assert.equal(selectWindow(`error: ${"x".repeat(100)}\n${input}`, { ...bash, budget: emptyWindow.length }), undefined);
});

test("long input can require windowing even when clipping alone fits the budget", () => {
	const input = ["head", "x".repeat(460), ...filler(6), "tail"].join("\n");
	const result = selectWindow(input, { ...bash, budget: 700, minSavingChars: 220 });
	assert.ok(result);
	assert.ok(input.length - result.text.length >= 220);
	assert.ok(result.text.endsWith(`tail\n${footer}`));
});

test("a long indented row cannot stall command shaping", () => {
	const input = ["head", `${" ".repeat(240_000)}payload`, ...filler(10), "tail"].join("\n");
	const result = selectWindow(input, { ...bash, intent: "payload" });
	assert.ok(result);
	assert.ok(result.text.length <= bash.budget);
	assert.ok(result.text.endsWith(`tail\n${footer}`));
});

test("a wide input stays bounded and over-limit inputs are left unchanged", () => {
	const lines = ["head", ...filler(12_000), "tail"];
	lines[8_410] = "only finding: aardvark";
	let seenChecks = 0;
	const options = { ...bash, intent: "aardvark", seen: () => { seenChecks++; return false; } };
	const result = selectWindow(lines.join("\n"), options);
	assert.ok(result);
	assert.ok(result.text.includes(lines[8_410]));
	assert.ok(result.text.length <= options.budget);
	assert.ok(seenChecks <= lines.length);
	assert.equal(selectWindow(`head\n${"x\n".repeat(100_000)}tail`, options), undefined);
	assert.ok(seenChecks <= lines.length);
});
