type Range = [number, number];

type WindowOptions = {
	budget: number;
	lineCap: number;
	minSavingChars: number;
	intent: string;
	footer: string;
	tool: string;
	seen?: (line: number, text: string) => boolean;
	lexical?: boolean;
	singleFile?: boolean;
	/** Pre-ranked, one-based output rows for offline selection comparisons. */
	order?: readonly number[];
};

type WindowResult = { text: string; retained: Range[]; omitted: Range[]; clipped: number[]; collapsed: Range[] };

type Row = {
	text: string;
	preview: string;
	kind: "body" | "directory" | "file" | "separator" | "blank" | "diagnostic";
	table?: number[];
	dir: number;
	file: number;
	prefixLength: number;
	kept: boolean;
	collapsed: boolean;
};

// The event handler is synchronous. Decline unusually large results instead of
// building an unbounded line index; the caller then preserves the original.
const MAX_CHARS = 1_048_576;
const MAX_ROWS = 32_768;
const CLIP = " … [line clipped]";
const ALREADY_SHAPED = /^(?:\[cut:\s|…\s*\[(?:lines?\s+)?\d|↺\s*:\d|\[(?:Showing lines|(?:Output|Result) truncated)\b)/i;
const DIAGNOSTIC = /^(?:(?:[\w.-]+:\s+)?(?:error|warning|warn|fatal|panic|exception)\b|(?:FAIL\b|not ok\b|Traceback \(most recent call last\):|Caused by:|AssertionError\b|Unhandled\b))/i;
const LOCATED_DIAGNOSTIC = /^(?:(?:[A-Za-z]:[\\/])?[^:]+:\d+(?::\d+)?:\s*|\d+:\d+\s+)(?:error|warning|warn|fatal|note)\b/i;
const NUMBERED = /^\*?[1-9]\d*(?:#[A-Za-z0-9]+)?[ \t]*[:|\-]/;
const PATH_LINE = /^(?:[A-Za-z]:[\\/])?[^:]+:[1-9]\d*(?::[1-9]\d*)?[:|]/;
const BRACKETS = /^[{}()[\];,]+$/;
const WORD = /[\p{L}\p{N}_]+/gu;

function mapRows(text: string, tool: string, lineCap: number, singleFile: boolean | undefined): { rows: Row[]; eol: string } | undefined {
	const rows: Row[] = [];
	let eol = "";
	let dir = 0;
	const directories: number[] = [];
	let file = 0;
	let matchFormat: "numbered" | "path" | undefined;
	for (let start = 0; start < text.length;) {
		if (rows.length === MAX_ROWS) return;
		const lf = text.indexOf("\n", start);
		const crlf = lf > start && text.charCodeAt(lf - 1) === 13;
		if (lf !== -1) {
			const ending = crlf ? "\r\n" : "\n";
			if (eol && eol !== ending) return;
			eol = ending;
		}
		const line = text.slice(start, lf === -1 ? text.length : lf - Number(crlf));
		start = lf === -1 ? text.length : lf + 1;
		const left = line.trimStart();
		if (ALREADY_SHAPED.test(left) || /[\x00-\x08\x0b-\x1f\x7f]/.test(line)) return;

		let kind: Row["kind"] = "body";
		let prefixLength = 0;
		if (!left) {
			kind = "blank";
		} else if (tool === "grep") {
			const heading = /^(#{1,32}) \S/.exec(line);
			if (heading) {
				const depth = heading[1].length - 1;
				if (depth > directories.length && depth > 1) return;
				directories.length = depth;
				dir = directories.at(-1) ?? 0;
				if (/[\\/]\s*$/.test(line)) {
					directories.push(rows.length + 1);
					file = 0;
					kind = "directory";
				} else {
					file = rows.length + 1;
					kind = "file";
				}
			} else if (/^(?:\.\.\.|--)\s*$/.test(left)) {
				kind = "separator";
			} else if (DIAGNOSTIC.test(left)) {
				kind = "diagnostic";
			} else {
				const numbered = NUMBERED.exec(left);
				const prefix = numbered ?? PATH_LINE.exec(left);
				const format = numbered ? "numbered" : "path";
				if (!prefix || (numbered && !file && !singleFile) || (matchFormat && matchFormat !== format)) return;
				prefixLength = line.length - left.length + prefix[0].length;
				matchFormat = format;
			}
		} else if (tool !== "read" && /^# .+[\\/]\s*$/.test(line)) {
			dir = rows.length + 1;
			file = 0;
			kind = "directory";
		} else if (tool !== "read" && /^(?:#{1,2} |diff --git |@@ )/.test(line)) {
			if (!line.startsWith("@@ ") && !line.startsWith("## ")) dir = 0;
			if (line.startsWith("diff --git ")) dir = rows.length + 1;
			file = rows.length + 1;
			kind = "file";
		} else if (tool !== "read" && (DIAGNOSTIC.test(left) || LOCATED_DIAGNOSTIC.test(left))) {
			kind = "diagnostic";
		} else if (tool === "read") {
			const numbered = NUMBERED.exec(left);
			if (numbered) prefixLength = line.length - left.length + numbered[0].length;
		}

		let preview = line;
		if (line.length > lineCap && kind !== "directory" && kind !== "file") {
			let end = Math.min(280, lineCap - CLIP.length);
			if (/[\ud800-\udbff]/.test(line.charAt(end - 1))) end--;
			if (end <= prefixLength) return;
			preview = line.slice(0, end) + CLIP;
		}
		rows.push({ text: line, preview, kind, dir, file, prefixLength, kept: false, collapsed: false });
		if (tool === "grep" && kind === "directory") dir = rows.length;
	}
	if (tool === "grep" && !matchFormat) return;
	if (tool !== "grep") {
		const body = (i: number) => rows[i].text.slice(rows[i].prefixLength).trim();
		for (let i = 1; i + 1 < rows.length; i++) {
			if (!/^\|(?:\s*:?-+:?\s*\|)+$/.test(body(i)) || !body(i - 1).startsWith("|") || !body(i + 1).startsWith("|")) continue;
			let title = i - 2;
			while (title >= 0 && !body(title)) title--;
			const first = title >= 0 && /^#{1,6}\s+/.test(body(title)) ? title : i - 1;
			const structure: number[] = [];
			for (let j = first; j <= i; j++) {
				if (rows[j].preview !== rows[j].text) return;
				rows[j].kind = "separator";
				structure.push(j + 1);
			}
			while (i + 1 < rows.length && body(i + 1).startsWith("|")) rows[++i].table = structure;
		}
	}
	return { rows, eol: eol || "\n" };
}

function rangeMarker(from: number, to: number, collapsed: boolean) {
	return collapsed ? `↺ :${from}-${to}` : `… [${from}-${to}]`;
}

// A Fenwick index of retained/barrier rows finds both ends of a missing range
// in O(log n). Replacing that range with two smaller ones is the exact change
// in rendered size, irrespective of the number of rows already selected.
class Anchors {
	private readonly tree: Uint32Array;
	private readonly top: number;

	constructor(rows: Row[]) {
		const n = rows.length;
		this.tree = new Uint32Array(n + 1);
		this.top = 1 << Math.floor(Math.log2(n));
		for (let i = 1; i <= n; i++) {
			const row = rows[i - 1];
			if (row.kept || row.collapsed) this.tree[i]++;
			const next = i + (i & -i);
			if (next <= n) this.tree[next] += this.tree[i];
		}
	}

	add(i: number, delta: 1 | -1) {
		for (; i < this.tree.length; i += i & -i) this.tree[i] += delta;
	}

	gap(i: number): Range {
		let before = 0;
		for (let j = i - 1; j > 0; j -= j & -j) before += this.tree[j];
		return [this.at(before) + 1, this.at(before + 1) - 1];
	}

	private at(rank: number) {
		if (!rank) return 0;
		let i = 0;
		for (let step = this.top; step; step >>= 1) {
			const next = i + step;
			if (next < this.tree.length && this.tree[next] < rank) {
				rank -= this.tree[next];
				i = next;
			}
		}
		return i + 1;
	}
}

function rankRows(rows: Row[], intent: string) {
	const terms = new Map<string, number>();
	for (const [word] of intent.slice(0, 4096).matchAll(WORD)) {
		if (word.length < 2 || word.length > 64) continue;
		const key = word.toLowerCase();
		if (!terms.has(key)) terms.set(key, terms.size);
		if (terms.size === 32) break;
	}
	if (!terms.size) return [];

	const frequency = new Uint32Array(terms.size);
	const masks = new Uint32Array(rows.length);
	for (let i = 0; i < rows.length; i++) {
		const row = rows[i];
		if (row.collapsed || row.kind === "blank" || row.kind === "separator" || row.kind === "diagnostic") continue;
		let mask = 0;
		for (const [word] of row.preview.matchAll(WORD)) {
			if (word.length > 64) continue;
			const term = terms.get(word.toLowerCase());
			if (term !== undefined) mask |= 1 << term;
		}
		if (row.kind === "body") {
			if (row.dir) mask |= masks[row.dir - 1];
			if (row.file) mask |= masks[row.file - 1];
			for (let bits = mask; bits; bits &= bits - 1) frequency[31 - Math.clz32(bits & -bits)]++;
		}
		masks[i] = mask;
	}

	const ranked: { line: number; score: number }[] = [];
	for (let i = 0; i < rows.length; i++) {
		let mask = masks[i];
		if (!mask || rows[i].kept || rows[i].kind !== "body") continue;
		let score = 0;
		while (mask) {
			const bit = 31 - Math.clz32(mask & -mask);
			score += 1 / frequency[bit];
			mask &= mask - 1;
		}
		ranked.push({ line: i + 1, score });
	}
	return ranked.sort((a, b) => b.score - a.score || a.line - b.line);
}

function extend(ranges: Range[], from: number, to: number) {
	const last = ranges.at(-1);
	if (last && last[1] + 1 === from) last[1] = to;
	else ranges.push([from, to]);
}

function render(rows: Row[], eol: string, footer: string): WindowResult {
	const retained: Range[] = [];
	const omitted: Range[] = [];
	const collapsed: Range[] = [];
	const clipped: number[] = [];
	const parts: string[] = [];
	for (let i = 0; i < rows.length;) {
		const row = rows[i];
		const from = i + 1;
		if (row.kept) {
			parts.push(row.preview);
			extend(retained, from, from);
			if (row.preview !== row.text) clipped.push(from);
			i++;
		} else {
			do i++; while (i < rows.length && !rows[i].kept && rows[i].collapsed === row.collapsed);
			parts.push(rangeMarker(from, i, row.collapsed));
			extend(omitted, from, i);
			if (row.collapsed) collapsed.push([from, i]);
		}
	}
	parts.push(footer);
	return { text: parts.join(eol), retained, omitted, clipped, collapsed };
}

export function selectWindow(text: string, options: WindowOptions): WindowResult | undefined {
	const { budget, lineCap, minSavingChars, intent, footer, tool, seen, lexical, singleFile } = options;
	const limit = Math.min(budget, text.length - Math.max(1, minSavingChars));
	if (limit <= footer.length || text.length > MAX_CHARS) return;
	const mapped = mapRows(text, tool, lineCap, singleFile);
	if (!mapped) return;
	const { rows, eol } = mapped;
	const rowCost = (row: Row) => row.preview.length + eol.length;
	const markerCost = (from: number, to: number, collapsed = false) =>
		from <= to ? rangeMarker(from, to, collapsed).length + eol.length : 0;

	const pin = (line: number) => {
		const row = rows[line - 1];
		row.kept = true;
		for (let d = row.dir; d; d = rows[d - 1].dir) {
			rows[d - 1].kept = true;
			if (rows[d - 1].dir === d) break;
		}
		if (row.file) rows[row.file - 1].kept = true;
		if (row.table) for (const n of row.table) rows[n - 1].kept = true;
	};
	let head = 0;
	let tail = 0;
	for (let i = 0; i < rows.length; i++) {
		const { kind } = rows[i];
		if (kind === "diagnostic") pin(i + 1);
		if (kind === "body" || kind === "diagnostic") {
			head ||= i + 1;
			tail = i + 1;
		}
	}
	if (!head) return;
	pin(head);
	pin(tail);

	let fullCost = footer.length;
	let runStart = 0;
	let runCost = 0;
	for (let i = 0; i <= rows.length; i++) {
		const row = rows[i];
		if (row && !row.kept && row.kind === "body" && seen?.(i + 1, row.text)) {
			if (!runStart) runStart = i + 1;
			runCost += rowCost(row);
			continue;
		}
		if (runStart) {
			const cost = markerCost(runStart, i, true);
			if (cost < runCost) {
				for (let j = runStart - 1; j < i; j++) rows[j].collapsed = true;
				fullCost += cost;
			} else fullCost += runCost;
			runStart = runCost = 0;
		}
		if (row) fullCost += rowCost(row);
	}

	if (fullCost <= limit) {
		for (const row of rows) row.kept = !row.collapsed;
		return render(rows, eol, footer);
	}
	if (text.length <= budget) return;

	let cost = footer.length;
	for (let i = 0; i < rows.length;) {
		const row = rows[i];
		if (row.kept) {
			cost += rowCost(row);
			i++;
		} else {
			const from = i + 1;
			do i++; while (i < rows.length && !rows[i].kept && rows[i].collapsed === row.collapsed);
			cost += markerCost(from, i, row.collapsed);
		}
	}
	if (cost > limit) return;
	const anchors = new Anchors(rows);

	// A contextual group is atomic; never publish a row without its headings.
	const attempt = (lines: number[]) => {
		const oldCost = cost;
		let inserted = 0;
		for (const line of lines) {
			const row = rows[line - 1];
			if (row.kept || row.collapsed) continue;
			const [from, to] = anchors.gap(line);
			cost += rowCost(row) + markerCost(from, line - 1) + markerCost(line + 1, to) - markerCost(from, to);
			row.kept = true;
			anchors.add(line, 1);
			lines[inserted++] = line;
		}
		if (cost <= limit) return true;
		for (let i = 0; i < inserted; i++) {
			rows[lines[i] - 1].kept = false;
			anchors.add(lines[i], -1);
		}
		cost = oldCost;
		return false;
	};
	const candidate = (line: number, withContext: boolean) => {
		const row = rows[line - 1];
		if (row.kept || row.collapsed || row.kind !== "body") return;
		const lines = [line];
		for (let d = row.dir; d; d = rows[d - 1].dir) {
			lines.push(d);
			if (rows[d - 1].dir === d) break;
		}
		if (row.file) lines.push(row.file);
		if (row.table) lines.push(...row.table);
		const required = lines.slice();
		if (withContext) {
			for (let other = line - 1; other >= Math.max(1, line - 4); other--) {
				const before = rows[other - 1];
				if (before.kind !== "body" || before.collapsed || before.file !== row.file || before.dir !== row.dir || before.table !== row.table) break;
				lines.push(other);
				if (!BRACKETS.test(before.preview.slice(before.prefixLength).trim())) break;
			}
			const after = rows[line];
			if (after?.kind === "body" && !after.collapsed && after.file === row.file && after.dir === row.dir && after.table === row.table) lines.push(line + 1);
			if (attempt(lines)) return;
			attempt(required);
			return;
		}
		attempt(lines);
	};
	if (options.order) {
		for (const line of options.order) candidate(line, true);
	} else if (lexical !== false) {
		for (const { line } of rankRows(rows, intent)) candidate(line, true);
	}
	for (let left = 1, right = rows.length; left <= right; left++, right--) {
		candidate(left, false);
		if (left !== right) candidate(right, false);
	}
	const result = render(rows, eol, footer);
	return result.text.length <= limit ? result : undefined;
}
