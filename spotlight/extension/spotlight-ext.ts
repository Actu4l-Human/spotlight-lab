/** Opt in with SPOTLIGHT_EXT=1. No recording, credential or model required. */
import { createHash } from "node:crypto";
import { realpathSync, statSync } from "node:fs";
import { basename, isAbsolute, resolve } from "node:path";
import { SpillStore } from "./spills";
import { selectWindow } from "./window";

// Only public OMP 19.8.2 hooks. This checkout does not depend on the OMP package.
type Fields = Record<string, unknown>;
type Context = { cwd: string; agent: { kind: string }; sessionManager: { getSessionId(): string; getLeafId(): string | null } };
type Response = { content: Fields[] } | { systemPrompt: string[] };
interface ExtensionAPI {
	on(event: string, handler: (event: Fields, ctx: Context) => Response | undefined): void;
	appendEntry(type: string, data: Fields): void;
	getActiveTools(): string[];
}

const GUIDE = "Local Spotlight: … [A-B] omits lines, ↺ :A-B marks previously shown lines. These are 1-based lines of the received tool output, NOT source file numbers. For gaps or clipped lines use read on the absolute [cut: path] footer as path:A-B:raw. Recover before expiry; if unavailable rerun the original tool more narrowly.";
const SEARCH = ["grep", "find", "glob"];
const REPORT = ["task", "wait", "edit", "write", "ast_edit"];
const MUTATION = ["edit", "write", "delete", "ast_edit"];
const RESET = ["session_start", "session_switch", "session_clear", "session_branch", "session_tree", "session_compact", "auto_compaction_end"];
const MAX_INPUT = 256 * 1024;
// A single spill line cannot be subdivided by OMP line selectors. Count UTF-8 including EOL.
const MAX_RAW_LINE_BYTES = 4096;
function oversizedLine(text: string): boolean {
	for (let start = 0; start < text.length;) {
		const lf = text.indexOf("\n", start);
		const end = lf < 0 ? text.length : lf + 1;
		if ((end - start) * 3 > MAX_RAW_LINE_BYTES && Buffer.byteLength(text.slice(start, end)) > MAX_RAW_LINE_BYTES) return true;
		start = end;
	}
	return false;
}
const NOTICE = /\[cut:|local:\/\/|(?:^|\n)\s*(?:↺ :\d|… \[(?:lines )?\d|\[?(?:showing (?:lines|files) \d|\d+ more lines in |more than \d+ matches|output truncated|truncated by ))/i;
const INSTRUCTION = /(?:^|[\\/])(?:(?:agents\.md|claude\.md|gemini\.md|skill\.md|\.cursorrules|copilot-instructions\.md)$|\.(?:omp|claude)[\\/])/i;
const SPILL_NAME = /^([a-f\d]{8}-(?:[a-f\d]{4}-){3}[a-f\d]{12})\.txt$/i;

function fields(value: unknown): Fields {
	return value && typeof value === "object" && !Array.isArray(value) ? value as Fields : {};
}
function integer(value: unknown, fallback: number, min = 1): number {
	if (value === undefined) return fallback;
	if (typeof value !== "number" || !Number.isSafeInteger(value) || value < min) throw Error("Invalid numeric setting");
	return value;
}
interface Settings {
	tools: Set<string>;
	lineCap: number;
	minSavingChars: number;
	lexical: boolean;
	budget: { search: number; other: number; program: number; report: number };
	storage: { dir?: string; maxBytes: number; maxAgeMs: number };
}
function settings(): Settings | undefined {
	if (process.env.SPOTLIGHT_EXT !== "1" || /^(1|true|yes|on)$/i.test(process.env.PI_SPOTLIGHT_EXPERIMENT ?? "")) return;
	const parsed: unknown = JSON.parse(process.env.SPOTLIGHT_EXT_CONFIG ?? "{}");
	const config = fields(parsed);
	if (config !== parsed || (config.enabled !== undefined && config.enabled !== true)) return;
	const tools: unknown = config.tools ?? ["grep"];
	if (!Array.isArray(tools) || !tools.every(t => typeof t === "string" && t.trim().length > 0)) return;
	if (config.lexical !== undefined && typeof config.lexical !== "boolean") return;
	const budget = fields(config.budget);
	const dir = config.spillDir === "" ? undefined : config.spillDir;
	if (dir !== undefined && (typeof dir !== "string" || !isAbsolute(dir))) return;
	return {
		tools: new Set<string>(tools), lineCap: integer(config.lineCap, 400, 16),
		minSavingChars: integer(config.minSavingChars, 200),
		lexical: config.lexical !== false,
		budget: { search: integer(budget.search, 2600), other: integer(budget.other, 3900),
			program: integer(budget.program, 7800), report: integer(budget.report, 12000) },
		storage: { dir, maxBytes: integer(config.maxBytes, 64 * 1024 * 1024), maxAgeMs: integer(config.maxAgeMs, 7 * 86400000) },
	};
}

function digest(...values: unknown[]): string {
	return createHash("sha256").update(JSON.stringify(values)).digest("hex").slice(0, 32);
}
function remember<T>(map: Map<string, T>, key: string, value: T, limit = 128) {
	map.delete(key);
	if (map.size >= limit) map.delete(map.keys().next().value!);
	map.set(key, value);
}
function partial(details: Fields, text: string) {
	const meta = fields(details.meta);
	return details.truncated || details.truncation || details.linesTruncated || details.fileLimitReached || details.perFileLimitReached ||
		details.summary || details.minimized || details.artifactId || details.suffixResolution || details.displayReadTargets ||
		details.binaryMatches || details.missingPaths || meta.truncation || meta.minimized || meta.artifactError || meta.artifactId ||
		Object.values(fields(meta.limits)).some(Boolean) || NOTICE.test(text);
}

// Peel only ordinary line selectors, never the colon in a drive letter. Any remaining selector is ineligible.
interface ReadTarget { path: string; resolved: string; selected: boolean }
function readTarget(input: Fields, details: Fields, cwd: string): ReadTarget | undefined {
	const raw = typeof input.path === "string" ? input.path : "";
	if (!raw || raw.includes("://") || raw.includes("\0")) return;
	const path = raw.replace(/(?::(?:raw|[\d,+-]+))+$/i, "");
	if (path.replace(/^[a-z]:[\\/]/i, "").includes(":")) return;
	const resolved = typeof details.resolvedPath === "string" ? details.resolvedPath : resolve(cwd, path);
	return { path, resolved, selected: path !== raw };
}
function completeRead(target: ReadTarget, cwd: string, input: Fields, details: Fields) {
	if (target.selected || input.raw || input.offset !== undefined || input.limit !== undefined || details.raw || details.url ||
		details.isDirectory || details.kind === "url" || INSTRUCTION.test(target.path)) return false;
	const file = realpathSync(target.resolved);
	return !INSTRUCTION.test(file) && realpathSync(resolve(cwd, target.path)) === file && statSync(file).isFile();
}

interface SessionState {
	session: string;
	branch: string;
	generation: number;
	pending: Map<string, { tool: string; intent: string; generation: number }>;
	seen: Map<string, { rows: Uint8Array; generation: number }>;
	cuts: Map<string, string>;
}

export default function spotlight(pi: ExtensionAPI): void {
	let config: Settings | undefined;
	try { config = settings(); } catch { return; }
	if (!config?.tools.size) return;
	const options = config;
	const store = new SpillStore(options.storage);
	let active: SessionState | undefined;
	let conflict = false;
	// The public extension API cannot ask the host whether read is permitted on a path.
	// Prove access through the ordinary agent/approval path, never via a filesystem read.
	let probe: { path: string; id: string; status: "pending" | "verified" | "failed" } | undefined;

	function handle(event: Fields, ctx: Context): Response | undefined {
		if (ctx.agent.kind !== "main") return;
		const type = event.type;
		if (type === "session_shutdown") {
			active = undefined;
			probe = undefined;
			store.close();
			return;
		}
		const session = ctx.sessionManager.getSessionId();
		if (!session) return;
		if (!active || session !== active.session || RESET.includes(String(type))) {
			if (active && active.session !== session) { probe = undefined; store.close(); }
			active = { session, branch: digest(session, ctx.sessionManager.getLeafId()), generation: 0,
				pending: new Map(), seen: new Map(), cuts: new Map() };
			store.resume(session, ctx.cwd);
		}
		const state = active;
		if (type === "before_agent_start" && Array.isArray(event.systemPrompt)) {
			if (conflict || !pi.getActiveTools().includes("read")) return;
			if (!probe) {
				const check = store.reserve(session, ctx.cwd);
				check.publish(check.id);
				probe = { path: check.path, id: check.id, status: "pending" };
			}
			const prompt = [...event.systemPrompt];
			if (!prompt.includes(GUIDE)) prompt.push(GUIDE);
			if (probe.status === "pending") prompt.push(`Before other tools, use native read once to verify access to this non-sensitive marker. If denied, do not retry or bypass policy; continue unshaped.\nSpotlight recovery check: read ${probe.path}:1-1:raw`);
			return { systemPrompt: prompt };
		}
		if (type === "turn_end" || type === "agent_end") {
			// A policy block can end the run without delivering a tool_result for the check.
			if (type === "agent_end" && probe?.status === "pending") probe.status = "failed";
			state.pending.clear();
			return;
		}
		const id = event.toolCallId;
		if (typeof id !== "string" || !id) return;
		const tool = event.toolName;
		const pending = state.pending.get(id);
		state.pending.delete(id);
		if (typeof tool !== "string") return;
		const enabled = options.tools.has("*") || options.tools.has(tool);
		if (type === "tool_execution_start" && enabled) {
			const intent = typeof event.intent === "string" ? event.intent.slice(0, 1024) : "";
			remember(state.pending, id, { tool, intent, generation: state.generation });
			return;
		}
		if (type !== "tool_result") return;
		const mutation = MUTATION.includes(tool) || (tool === "bash" && fields(event.details).access === "write");
		if (mutation) {
			state.seen.clear(); state.pending.clear(); state.cuts.clear();
		}
		if (!enabled && tool !== "read") return;
		const started = performance.now();
		const input = fields(event.input), details = fields(event.details);
		// Match OMP's generic hook: one line coordinate space across all text parts.
		const blocks: Fields[] = Array.isArray(event.content) ? event.content : [];
		const parts: string[] = [];
		let size = 0;
		let malformed = false;
		for (const block of blocks) {
			if (!block || typeof block.type !== "string") { malformed = true; break; }
			if (block.type !== "text") continue;
			if (typeof block.text !== "string") { malformed = true; break; }
			size += block.text.length + Number(parts.length > 0);
			if (size <= MAX_INPUT) parts.push(block.text);
		}
		const log = (reason: string, extra: Fields = {}) => {
			try {
				pi.appendEntry("stencil.spotlight", {
					sessionId: digest(session), branchId: state.branch, callId: digest(session, id), tool,
					inChars: size, outChars: size, reason, elapsedMs: performance.now() - started, ...extra,
				});
			} catch { /* Journaling is optional and never part of publishing a cut. */ }
			return undefined;
		};
		try {
			if (malformed || size > MAX_INPUT) return log("ineligible");
			const text = parts.join("\n");
			const target = tool === "read" ? readTarget(input, details, ctx.cwd) : undefined;
			if (probe && tool === "read" && input.path === `${probe.path}:1-1:raw` && event.parentToolCallId === undefined) {
				probe.status = event.isError === false && text === probe.id && !partial(details, text) ? "verified" : "failed";
				return log(`probe-${probe.status}`);
			}
			if (target && store.isSpill(target.resolved, ctx.cwd)) {
				if (probe && (event.isError || partial(details, text))) probe.status = "failed";
				let path = target.resolved;
				try { path = realpathSync(path); } catch { /* May have expired. */ }
				return log(event.isError ? "recovery-unavailable" : "recovery", {
					recoveryOf: SPILL_NAME.exec(basename(path))?.[1], ranged: target.selected,
				});
			}
			if (details.spotlight) conflict = true;
			if (conflict) return log("upstream-spotlight");
			if (!enabled || event.parentToolCallId !== undefined) return log("excluded");
			if (event.isError !== false || !text || text.includes("\0") || (event.details != null && event.details !== details)) return log("ineligible");
			const report = REPORT.includes(tool) || (tool === "eval" && input.archive === true) || /^diff --git /m.test(text);
			const budget = report ? options.budget.report : SEARCH.includes(tool) ? options.budget.search
				: tool === "bash" || tool === "eval" ? options.budget.program : options.budget.other;
			if (text.length <= options.minSavingChars || text.length <= Math.min(budget, options.lineCap)) return log("small");
			if (partial(details, text)) return log("partial");
			if (tool === "read" && (!target || !completeRead(target, ctx.cwd, input, details))) return log("excluded-read");
			if (SEARCH.includes(tool) && (input.skip || String(input.path).includes("://") || (tool === "grep" && typeof input.pattern !== "string"))) return log("excluded-search");
			if (tool === "bash" && (typeof input.command !== "string" || details.isBackground || details.cancelled ||
				details.exitCode || details.timedOut || details.outputIncomplete || details.async || details.service ||
				(Array.isArray(details.backgroundJobs) && details.backgroundJobs.length))) return log("excluded-program");
			if (!pi.getActiveTools().includes("read")) return log("no-read");
			if (probe?.status !== "verified") return log("recovery-unverified");
			if (oversizedLine(text)) return log("oversized-line");

			const request = digest(session, ctx.cwd, tool, Object.keys(input).filter(key => key !== "i").sort().map(key => [key, input[key]]));
			const rerunOf = state.cuts.get(request);
			// Require an exact result fingerprint as well as an identical source and coordinates. A
			// changed heading or inserted row invalidates reuse, even when individual lines match.
			const source = digest(request, target?.resolved, details.files, text);
			// OMP can supersede an earlier file read when a newer one arrives.
			const previous = tool !== "read" ? state.seen.get(source) : undefined;
			const call = pending?.tool === tool ? pending : undefined;
			const visible = previous && call && previous.generation <= call.generation ? previous.rows : undefined;
			const fallback = target ? basename(target.path) : input.query ?? input.pattern ?? input.path ?? input.command ?? input.code;
			const intent = call?.intent.trim() || (typeof fallback === "string" ? fallback.slice(0, 1024) : "");
			const spill = store.reserve(session, ctx.cwd);
			const cut = selectWindow(text, {
				budget, lineCap: options.lineCap, minSavingChars: options.minSavingChars,
				singleFile: Array.isArray(details.files) && details.files.length === 1,
				tool, intent, lexical: options.lexical, footer: `[cut: ${spill.path}]`, seen: visible ? line => visible[line] === 1 : undefined,
			});
			if (!cut) return log("unchanged", { rerunOf });
			try { spill.publish(text); } catch { return log("storage-failed", { rerunOf }); }
			if (call && !mutation && tool !== "read") {
				const rows = previous?.rows ?? new Uint8Array(1 + Math.max(cut.retained.at(-1)?.[1] ?? 0, cut.omitted.at(-1)?.[1] ?? 0));
				for (const [first, last] of cut.retained) rows.fill(1, first, last + 1);
				for (const line of cut.clipped) rows[line] = 0;
				remember(state.seen, source, { rows, generation: ++state.generation }, 64);
			}
			remember(state.cuts, request, spill.id);
			log("cut", { rerunOf, spillId: spill.id, outChars: cut.text.length, retained: cut.retained,
				omitted: cut.omitted, clipped: cut.clipped, collapsed: cut.collapsed });
			const content: Fields[] = [];
			let emitted = false;
			for (const block of blocks) {
				if (block.type !== "text") content.push(block);
				else if (!emitted) {
					content.push({ ...block, text: cut.text });
					emitted = true;
				}
			}
			return { content };
		} catch { return log("shaping-failed"); }
	}
	for (const type of [...RESET,
		"session_shutdown", "turn_end", "agent_end", "before_agent_start", "tool_execution_start", "tool_execution_end", "tool_result"]) {
		pi.on(type, (event, ctx) => {
			try { return handle(event, ctx); } catch { return undefined; }
		});
	}
}
