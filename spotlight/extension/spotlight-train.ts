/** Opt-in observation for OMP 19.8.3. Local by default; remote delivery requires explicit URL and key. */
import { createHmac, randomBytes, randomUUID } from "node:crypto";
import { closeSync, ftruncateSync, lstatSync, mkdirSync, openSync, realpathSync, statSync, writeSync } from "node:fs";
import { homedir } from "node:os";
import { dirname, extname, isAbsolute, join, relative, resolve, sep } from "node:path";

// Structural slice of OMP's API; its TypeScript package is not a dependency of this checkout.
interface ExtensionContext {
	cwd: string;
	agent: { kind: "main" | "sub" };
	hasUI: boolean;
	ui: { notify(message: string, type: "warning"): void };
	sessionManager: {
		getSessionId(): string;
		getHeader?(): unknown;
		getLeafEntry?(): unknown;
		getEntry?(id: string): unknown;
	};
}

type EventName =
	| "tool_execution_start" | "tool_execution_end" | "tool_result" | "turn_end" | "agent_end"
	| "session_start" | "session_clear" | "session_switch" | "session_branch" | "session_shutdown";
interface ExtensionAPI {
	on(event: EventName, handler: (event: unknown, ctx: ExtensionContext) => void): void;
}

type Tool = "read" | "grep";
type CallArgs = { path: string; pattern?: string; case?: boolean; skip?: number };

const MAX_TEXT = 16_384;
const MAX_FILE_BYTES = 16 * 1024 * 1024;
const MAX_PENDING = 128;
const TEXT_EXTENSIONS: Record<string, true> = {
	".c": true, ".cc": true, ".cpp": true, ".cs": true, ".css": true, ".go": true, ".h": true,
	".hpp": true, ".html": true, ".java": true, ".js": true, ".jsx": true, ".kt": true, ".lua": true,
	".md": true, ".mdx": true, ".mjs": true, ".php": true, ".py": true, ".rb": true, ".rs": true,
	".sh": true, ".sql": true, ".swift": true, ".ts": true, ".tsx": true, ".txt": true, ".vue": true,
};
const PRIVATE_PATH = /(?:^|[._-])(?:auth|credentials?|env|id_(?:rsa|dsa|ecdsa|ed25519)|keyrings?|passwords?|private|secrets?|sessions?|tokens?|node_modules)(?:[._-]|$)/i;
const CREDENTIAL_CONTENT = [
	/\b(?:bearer|basic)\s+[\w+/=.-]{3,}/i,
	/(?<![a-z\d])(?:authorization|cookie|set-cookie|password|passwd|pwd|secret|(?:auth|access|session|refresh)?[_ -]?token|api[_ -]?key|(?:access|private|signing)[_ -]?key|client[_ -]?secret|credential)[\w.-]{0,48}["'`]?\s*[:=]\s*["'`]?(?![\s=:])\S/i,
	/-----BEGIN [A-Z0-9 -]+-----|\b(?:AKIA|ASIA)[A-Z0-9]{16}\b|\b(?:gh[pousr]_|github_pat_|sk[-_](?:live|test|proj)[-_]|sk-|xox[baprs]-|AIza)[\w-]{8,}/,
	/\beyJ[\w-]{8,}\.[\w-]+\.[\w-]+|\b[a-f0-9]{32,}\b|\b(?=[A-Za-z0-9+/]{24,}[=\s"'`]|[A-Za-z0-9+/]{24,}$)(?=[A-Za-z0-9+/]*\d)(?=[A-Za-z0-9+/]*[A-Z])(?=[A-Za-z0-9+/]*[a-z])[A-Za-z0-9+/]{24,}/m,
	/\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b|:\/\/[^/\s]+@|[?&](?:key|api_key|password|secret|access_token|token)=/i,
	/\$\$SEC\d+\$\$|\[redacted|<redacted|(?:^|[\s"'`])(?:[A-Za-z]:[\\/](?:Users|Documents and Settings)[\\/]|\/(?:home|Users|root)\/)/im,
];

function record(value: unknown): Record<string, unknown> | undefined {
	return typeof value === "object" && value !== null && !Array.isArray(value)
		? value as Record<string, unknown> : undefined;
}

function isTool(value: unknown): value is Tool {
	return value === "read" || value === "grep";
}

function hasCredentials(value: string): boolean {
	return CREDENTIAL_CONTENT.some(pattern => pattern.test(value));
}

function metadata(value: unknown, limit: number): string | undefined {
	if (typeof value !== "string" || value.length > limit || /[\x00-\x1f\x7f]|:\/\//.test(value) || hasCredentials(value)) return;
	if (/[a-z]:[\\/]|\\\\|(?:^|[\s"'`=(])\/[\w.-]/i.test(value)) return;
	return value.trim() ? value : undefined;
}

function within(root: string, path: string): string | undefined {
	const local = relative(root, path);
	return local === ".." || local.startsWith(`..${sep}`) || isAbsolute(local) ? undefined : local;
}

function sourceFile(root: string, value: unknown): { target: string; source: string } | undefined {
	if (typeof value !== "string" || value.length > 512) return;
	const portable = value.replaceAll("\\", "/");
	// Only OMP's numeric line selectors and :raw, not archive members or internal/remote URLs.
	const match = /^(?<file>(?:[A-Za-z]:\/)?[^:]+)(?<selector>:(?:-?\d+(?:[-+]\d*)?(?:,-?\d+(?:[-+]\d*)?)*(?::raw)?|raw))?$/.exec(portable);
	if (!match?.groups || portable.startsWith("//")) return;
	const { file, selector = "" } = match.groups;
	if (file.split("/").includes("..")) return;
	const target = resolve(root, file);
	const local = within(root, target);
	if (!local || !Object.hasOwn(TEXT_EXTENSIONS, extname(local).toLowerCase())) return;
	const source = local.replaceAll("\\", "/");
	if (source.split("/").some(part => !/^[a-z\d_-][a-z\d._-]*$/i.test(part) || PRIVATE_PATH.test(part)) || hasCredentials(source)) return;
	try {
		// Refuse aliases that could redirect a safe-looking workspace path to sensitive material.
		const actual = realpathSync(target);
		if (relative(target, actual) !== "") return;
		const stat = statSync(actual);
		if (!stat.isFile() || stat.nlink !== 1) return;
	} catch {
		return;
	}
	return { target, source: source + selector };
}

function callArgs(tool: Tool, input: Record<string, unknown>, details: unknown, cwd: string): CallArgs | undefined {
	let root: string;
	try {
		root = realpathSync(cwd);
	} catch {
		return;
	}
	const path = sourceFile(root, input.path);
	if (!path) return;
	const info = record(details);
	if (tool === "read") {
		if (typeof info?.resolvedPath !== "string" || !isAbsolute(info.resolvedPath) || relative(path.target, info.resolvedPath) !== "") return;
		return { path: path.source };
	}
	const files = info?.files;
	if (!Array.isArray(files) || files.length !== 1 || typeof files[0] !== "string" || relative(path.target, resolve(root, files[0])) !== "") return;
	const pattern = metadata(input.pattern, 256);
	if (!pattern) return;
	return {
		path: path.source,
		pattern,
		...(typeof input.case === "boolean" && { case: input.case }),
		...(typeof input.skip === "number" && Number.isSafeInteger(input.skip) && input.skip >= 0 && { skip: input.skip }),
	};
}

function captureText(content: unknown, minChars: number): string | undefined {
	if (!Array.isArray(content) || content.length === 0 || content.length > 32) return;
	const parts: string[] = [];
	let chars = content.length - 1;
	for (const part of content) {
		const item = record(part);
		if (item?.type !== "text" || typeof item.text !== "string") return;
		chars += item.text.length;
		if (chars > MAX_TEXT) return;
		parts.push(item.text);
	}
	if (chars < minChars) return;
	const text = parts.length === 1 ? parts[0] : parts.join("\n");
	return /[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]/.test(text) || hasCredentials(text) ? undefined : text;
}

function id(value: unknown): value is string {
	return typeof value === "string" && value.length > 0 && value.length <= 256;
}

function openCapture(path: string, cwd: string, isDefault: boolean): number {
	if (!isAbsolute(path) || /^(?:\\\\|\/\/)/.test(path) || path.replace(/^[a-z]:/i, "").includes(":") || extname(path).toLowerCase() !== ".jsonl") {
		throw new Error("Invalid capture path");
	}
	const parent = dirname(path);
	if (within(realpathSync(cwd), parent) !== undefined) {
		throw new Error("Capture is in the workspace");
	}
	// Walk to the existing ancestor before mkdir so a symlink does not route creation elsewhere.
	let existing = parent;
	while (true) {
		let actual: string;
		try {
			actual = realpathSync(existing);
		} catch (error) {
			const ancestor = dirname(existing);
			if (!isDefault || (error as NodeJS.ErrnoException).code !== "ENOENT" || existing === ancestor) throw error;
			existing = ancestor;
			continue;
		}
		if (relative(existing, actual) !== "") throw new Error("Unsafe capture directory");
		break;
	}
	// A user-selected destination can also be in a checkout, including a linked worktree.
	for (let folder = existing; ; folder = dirname(folder)) {
		const marker = lstatSync(join(folder, ".git"), { throwIfNoEntry: false });
		if (marker) throw new Error("Capture is in a Git checkout");
		if (dirname(folder) === folder) break;
	}
	if (existing !== parent) mkdirSync(parent, { recursive: true, mode: 0o700 });
	const dir = statSync(parent);
	// Windows file privacy depends on the directory's inherited ACL, not on POSIX modes.
	if (!dir.isDirectory() || (process.getuid && (dir.uid !== process.getuid() || (dir.mode & (isDefault ? 0o077 : 0o022))))) {
		throw new Error("Unsafe capture directory permissions");
	}
	return openSync(path, "wx", 0o600);
}

// Never spread upstream details: request contains conversation text, commands and paths.
const PUBLIC_TOOLS = ["read", "grep", "glob", "find", "bash", "eval", "task", "wait", "edit", "write", "ast_edit", "ast_grep", "lsp", "web_search"];
const STEPS = ["none", "outline", "docs", "fold", "seen", "window", "valve", "line-cap", "plain-cap", "compact", "dump", "test-runs"];
function count(value: unknown): number | undefined {
	return typeof value === "number" && Number.isSafeInteger(value) && value >= 0 ? value : undefined;
}

function shapeJournal(manager: ExtensionContext["sessionManager"], event: Record<string, unknown>) {
	let entry = record(manager.getLeafEntry?.());
	// Parallel calls can append entries between shaping and this hook. Do not copy or scan the entire journal.
	for (let depth = 0; entry && depth < 64; depth++) {
		if (entry.type === "custom" && entry.customType === "spotlight:shape") {
			const data = record(entry.data);
			if (data && data.toolCallId === event.toolCallId && data.tool === event.toolName) return data;
		}
		entry = typeof entry.parentId === "string" ? record(manager.getEntry?.(entry.parentId)) : undefined;
	}
}

type CandidateAnchor = [renderedLine: number, wireItem: number];
type AnchorRejection = "holdout" | "score_free" | "failure" | "multiple_requests" | "windowed_read" | "path_read"
	| "invalid_heat" | "truncated_heat" | "invalid_map" | "truncated_map" | "none";
type AnchorReason = AnchorRejection | "eligible" | "no_trace" | "no_original" | "journal_missing" | "journal_mismatch";
type AnchorEvidence = {
	spotlightAnchorReason: AnchorReason;
	spotlightOriginal?: { requests: number; failedRequests: number; items: number; candidateAnchors?: CandidateAnchor[] };
};

function candidateAnchors(trace: Record<string, unknown>, original: Record<string, unknown>, content: unknown, items: number): CandidateAnchor[] | AnchorRejection {
	// Only a plain-output window: file-aware reads may add gutters, and other steps can score transformed views.
	if (original.windows !== undefined || (typeof original.start === "number" && original.start > 1)) return "windowed_read";
	if (trace.tool === "read" || original.path !== undefined) return "path_read";
	if (!Array.isArray(trace.steps) || !trace.steps.includes("window") || !trace.steps.every(step =>
		step === "window" || step === "seen" || step === "lines")) return "none";
	const { heat, map, lines } = original;
	const originalLines = count(lines);
	// The pinned host only records heat for the first 5,000 rows; trailing unscored rows are implicit.
	if (!originalLines || typeof heat !== "string" || heat.length > originalLines || /[^0-9-]/.test(heat)) return "invalid_heat";
	if (originalLines > 5000) return "truncated_heat";
	if (original.start !== 1 || !Array.isArray(map) || !Array.isArray(content) || content.length !== 1) return "invalid_map";
	const block = record(content[0]);
	if (block?.type !== "text" || typeof block.text !== "string" || block.text.length !== trace.outChars) return "invalid_map";
	if (map.length > 5000 || block.text.length > 128 * 1024) return "truncated_map";
	const rendered = block.text.split("\n");
	if (rendered.length !== map.length) return rendered.length > map.length ? "truncated_map" : "invalid_map";
	const ordinal: number[] = [];
	let scored = 0;
	for (let i = 0; i < heat.length; i++) ordinal.push(heat[i] === "-" ? -1 : scored++);
	if (scored !== items) return "invalid_heat";
	const anchors: CandidateAnchor[] = [];
	let previous = 0;
	for (const [i, position] of map.entries()) {
		if (position === null) continue;
		const first = count(Array.isArray(position) ? position[0] : position);
		const last = count(Array.isArray(position) ? position[1] : position);
		if (first === undefined || last === undefined || first <= previous || last < first || last > originalLines ||
			(Array.isArray(position) && position.length !== 2)) return "invalid_map";
		previous = last;
		// Range markers are not data. OMP can also map a clipped prefix as a numeric entry.
		const candidate = ordinal[first - 1];
		if (typeof position === "number" && candidate >= 0 && /\S/.test(rendered[i]) &&
			!/ …\[\+[\d,]+ chars: line \d+\]$/.test(rendered[i])) anchors.push([i, candidate]);
	}
	return anchors.length ? anchors : "none";
}

function originalEvidence(type: "tool_result" | "tool_execution_end", event: Record<string, unknown>, manager: ExtensionContext["sessionManager"]) {
	const result = type === "tool_execution_end" ? record(event.result) : event;
	const trace = record(record(result?.details)?.spotlight);
	const failed = event.isError !== false;
	if (!trace || trace.tool !== event.toolName || !Number.isSafeInteger(trace.savedTokens)) return { spotlightAnchorReason: failed ? "failure" : "no_trace" };
	const original = record(trace.original);
	const noSteps = Array.isArray(trace.steps) && trace.steps.length === 1 && trace.steps[0] === "none";
	const spotlightProcessing = {
		noSteps, scoreFree: trace.scoreFree === true, holdout: trace.holdout === true, gated: trace.gated === true,
		hasOriginal: !!original, hasRankingMetadata: !!record(trace.request),
		sizeChanged: typeof trace.inChars === "number" && typeof trace.outChars === "number" ? trace.inChars !== trace.outChars : undefined,
	};
	if (failed) return { spotlightProcessing, spotlightAnchorReason: "failure" };
	if (!original) return { spotlightProcessing, spotlightAnchorReason: noSteps && trace.savedTokens === 0 ? "unchanged" : "no_original" };
	return { spotlightProcessing, ...mappedEvidence(event, manager, trace, original, result?.content) };
}

function mappedEvidence(event: Record<string, unknown>, manager: ExtensionContext["sessionManager"], trace: Record<string, unknown>, original: Record<string, unknown>, content: unknown): AnchorEvidence {
	// Trace detail fields are replaceable by tools/hooks and getArtifactPath is not call-scoped. Do not use
	// either URL in the details to read content. The journal corroborates these metrics, not any artifact.
	const journal = shapeJournal(manager, event);
	if (!journal) return { spotlightAnchorReason: "journal_missing" };
	if (count(trace.inChars) === undefined || count(trace.outChars) === undefined ||
		journal.inChars !== trace.inChars || journal.outChars !== trace.outChars) return { spotlightAnchorReason: "journal_mismatch" };
	const usage = record(journal.spotlight);
	const requests = count(usage?.calls);
	const failedRequests = count(usage?.failures);
	const items = count(record(journal.stats)?.spotlightItems) ?? (requests === 0 ? 0 : undefined);
	if (requests === undefined || failedRequests === undefined || failedRequests > requests || items === undefined) {
		return { spotlightAnchorReason: "journal_mismatch" };
	}
	const spotlightOriginal = { requests, failedRequests, items };
	let anchors: CandidateAnchor[] | AnchorRejection;
	// Held-out/gated traces describe a different rendering than the one available to these hooks.
	if (journal.holdout === true || trace.holdout === true || trace.gated === true) anchors = "holdout";
	else if (journal.scoreFree === true || trace.scoreFree === true) anchors = "score_free";
	else if (failedRequests > 0) anchors = "failure";
	else if (requests > 1) anchors = "multiple_requests";
	else if (requests === 0) anchors = "none";
	else anchors = candidateAnchors(trace, original, content, items);
	return typeof anchors === "string" ? { spotlightAnchorReason: anchors, spotlightOriginal } : {
		spotlightAnchorReason: "eligible", spotlightOriginal: { ...spotlightOriginal, candidateAnchors: anchors },
	};
}

function recordedParentSessionId(manager: ExtensionContext["sessionManager"], sessionId: string) {
	const header = record(manager.getHeader?.());
	const parent = header?.parentSession;
	// OMP 19.8.3 can put a session file path here instead of a minted UUIDv7. Never read or infer from a path.
	if (header?.type === "session" && header.id === sessionId && typeof parent === "string" && parent.length === 36 &&
		/^[\da-f]{8}-[\da-f]{4}-7[\da-f]{3}-[89ab][\da-f]{3}-[\da-f]{12}$/i.test(parent)) return parent;
}

function traceSummary(tool: string, details: unknown) {
	const trace = record(record(details)?.spotlight);
	if (!trace || trace.tool !== tool || !Number.isSafeInteger(trace.savedTokens)) return { status: "untraced" };
	const original = record(trace.original);
	const request = record(trace.request);
	const model = request?.model;
	const thinking = request?.thinking;
	const scoreFree = trace.scoreFree === true;
	const heat = original?.heat;
	const why = original?.why;
	const lines = count(original?.lines);
	const limit = Math.min(lines ?? 0, 5000);
	// Heat is an ordinal rank (0..9), not a wire score. Never infer a model from a cut alone.
	const ranks = typeof heat === "string" && heat.length <= limit && /^[0-9-]+$/.test(heat) ? heat : undefined;
	const ranked = !scoreFree && !!request && ranks !== undefined && /\d/.test(ranks);
	const steps = Array.isArray(trace.steps) ? trace.steps.slice(0, 16).filter(step => STEPS.includes(step)) : [];
	return {
		status: scoreFree ? "score-free" : ranked ? "ranked" : "traced",
		spotlight: {
			steps, holdout: trace.holdout === true, scoreFree,
			model: typeof model === "string" && /^whiskers-(?:latest|\d{1,3}\.\d{1,3}\.\d{1,3})$/.test(model) ? model : request ? "other" : undefined,
			thinking: typeof thinking === "string" && ["low", "med", "high", "max"].includes(thinking) ? thinking : undefined,
			inChars: count(trace.inChars), outChars: count(trace.outChars), plainChars: count(trace.plainChars),
			inTokens: count(trace.inTokens), outTokens: count(trace.outTokens), plainTokens: count(trace.plainTokens),
			savedTokens: trace.savedTokens, cappedTokens: count(trace.cappedTokens),
			lines, start: count(original?.start), heat: ranks,
			why: typeof why === "string" && why.length <= limit && /^[asncbrf-]+$/.test(why) ? why : undefined,
		},
	};
}

// The plain HTTP form is only for a loopback SSH forward. Never redirect the bearer or payload.
function observationUrl(value: string, token: string): URL | undefined {
	if (!/^[A-Za-z0-9_-]{32,128}$/.test(token) || !URL.canParse(value)) return;
	const url = new URL(value);
	if (url.username || url.password || url.search || url.hash || url.pathname !== "/v1/observations") return;
	if (url.protocol === "https:" || (url.protocol === "http:" && url.hostname === "127.0.0.1" && url.port)) return url;
}

export default function spotlightTrain(pi: ExtensionAPI): void {
	const full = process.env.SPOTLIGHT_TRAIN === "full";
	const traceMode = process.env.SPOTLIGHT_TRAIN === "spotlight";
	if (!full && !traceMode && process.env.SPOTLIGHT_TRAIN !== "1") return;
	const includeText = !traceMode || process.env.SPOTLIGHT_TRAIN_TEXT === "1";
	const destination = process.env.SPOTLIGHT_TRAIN_URL;
	const token = destination === undefined ? "" : process.env.SPOTLIGHT_COLLECTOR_TOKEN ?? "";
	const remote = destination === undefined ? undefined : observationUrl(destination, token);
	const configuredOut = process.env.SPOTLIGHT_TRAIN_OUT;
	const path = configuredOut ?? join(homedir(), ".omp", "spotlight-training", `spotlight-train-${randomUUID()}.jsonl`);
	const configuredMin = Number(process.env.SPOTLIGHT_TRAIN_MIN ?? 400);
	const minChars = Number.isSafeInteger(configuredMin) && configuredMin >= 1 && configuredMin <= MAX_TEXT ? configuredMin : 400;
	const key = randomBytes(32);
	const pseudonym = (...parts: string[]) => createHmac("sha256", key).update(JSON.stringify(parts)).digest("hex").slice(0, 32);
	const pending = new Map<string, { tool: Tool; intent: string }>();
	const observations = new Map<string, { tool: Tool; intent: string; source: string; args: CallArgs; text: string; lines: number }>();
	let fd: number | undefined;
	let written = 0;
	let stopped = false;
	let uploads = Promise.resolve();
	let queued = 0;
	let queuedBytes = 0;
	let dropped = 0;

	function drop(ctx: ExtensionContext, reason: string) {
		dropped++;
		// A busy or unavailable collector should not flood the agent UI.
		if (dropped !== 1 && dropped % 100 !== 0) return;
		const message = `Spotlight: ${dropped} event(s) dropped (${reason}); recording continues.`;
		if (ctx.hasUI) ctx.ui.notify(message, "warning");
		else console.warn(message);
	}

	const stop = (ctx: ExtensionContext, warning?: string) => {
		if (stopped) return;
		stopped = true;
		pending.clear();
		observations.clear();
		if (fd !== undefined) {
			try { closeSync(fd); }
			catch { warning ??= "could not close its capture file"; }
			fd = undefined;
		}
		if (!warning) return;
		const message = `Spotlight training recorder stopped: ${warning}.`;
		if (ctx.hasUI) ctx.ui.notify(message, "warning");
		else console.warn(message);
	};

	function deliver(ctx: ExtensionContext, row: string, bytes: number) {
		if (!remote) return stop(ctx, "invalid remote configuration");
		if (row.includes(token)) return full ? drop(ctx, "unsafe row") : stop(ctx, "unsafe row");
		if (full) {
			if (queued >= 256 || queuedBytes + bytes > 32 * 1024 * 1024) return drop(ctx, "remote queue full");
		} else if (queued >= 32) {
			return stop(ctx, "remote queue full; unsent observations dropped");
		}
		queued++;
		queuedBytes += bytes;
		uploads = uploads.then(async () => {
			if (stopped) return;
			// Start the deadline on dispatch, not while waiting behind another upload.
			const timeout = full ? 3000 + Math.ceil(bytes / 1024) * 2 : 3000;
			const response = await fetch(remote, {
				method: "POST", redirect: "error", signal: AbortSignal.timeout(timeout), body: row,
				headers: { "content-type": "application/json", authorization: `Bearer ${token}` },
			});
			await response.body?.cancel();
			if (response.status !== 204) throw Error("Observation rejected");
		}).catch(() => full ? drop(ctx, "remote delivery failed") : stop(ctx, "remote delivery failed; check network access, certificate trust and collector token"))
			.finally(() => { queued--; queuedBytes -= bytes; });
	}

	function append(ctx: ExtensionContext, data: object) {
		const row = JSON.stringify(data) + "\n";
		const bytes = Buffer.byteLength(row);
		if (full && bytes > MAX_FILE_BYTES) {
			drop(ctx, "event over 16 MiB");
			return;
		}
		if (!full && written + bytes > MAX_FILE_BYTES) {
			stop(ctx, "capture reached its 16 MiB limit");
			return;
		}
		try {
			if (destination !== undefined) {
				deliver(ctx, row, bytes);
				written += bytes;
				return;
			}
			fd ??= openCapture(path, ctx.cwd, configuredOut === undefined);
			if (writeSync(fd, row) !== bytes) throw new Error("Incomplete capture write");
			written += bytes;
		} catch {
			if (fd !== undefined) {
				try { ftruncateSync(fd, written); }
				catch { /* A failed device may not allow rolling back a partial row. */ }
			}
			stop(ctx, "could not create or write a private capture file");
		}
	}

	if (full) {
		const label = (name: string) => {
			const value = process.env[name];
			return value && /^[\w.-]{1,96}$/.test(value) ? value : undefined;
		};
		const run = { recorderVersion: "1.7.0", runId: randomUUID(), taskId: label("SPOTLIGHT_TASK_ID"),
			repoId: label("SPOTLIGHT_REPO_ID"), ompVersion: label("SPOTLIGHT_OMP_VERSION") };
		const starts = new Map<string, number>();
		let sequence = 0;
		// Preserve each stage independently: advisor events need not have a matching execution_end.
		for (const type of ["tool_execution_start", "tool_result", "tool_execution_end"] as const) {
			pi.on(type, (value, ctx) => {
				if (stopped) return;
				const event = record(value);
				if (!event || !id(event.toolCallId) || !id(event.toolName)) return;
				try {
					const { sessionManager } = ctx;
					const sessionId = sessionManager.getSessionId();
					const parentSessionId = recordedParentSessionId(sessionManager, sessionId);
					const evidence = type === "tool_execution_start" ? undefined : originalEvidence(type, event, sessionManager);
					const now = performance.now();
					const call = JSON.stringify([sessionId, ctx.agent.kind, event.toolCallId]);
					if (type === "tool_execution_start") {
						if (starts.size >= MAX_PENDING) starts.delete(starts.keys().next().value!);
						starts.set(call, now);
					}
					const began = starts.get(call);
					if (type === "tool_execution_end") starts.delete(call);
					const result = type === "tool_execution_end" ? record(event.result) : event;
					const content = result?.content;
					let textChars = 0, renderedLines = 0, clippedLines = 0;
					if (Array.isArray(content)) for (const block of content) {
						if (block?.type !== "text" || typeof block.text !== "string") continue;
						textChars += block.text.length;
						renderedLines++;
						for (const _ of block.text.matchAll(/\n/g)) renderedLines++;
						for (const _ of block.text.matchAll(/ …\[\+[\d,]+ chars: line \d+\]$/gm)) clippedLines++;
					}
					const capture = { ...run, sequence: ++sequence, dropped, queued, queuedBytes,
						elapsedMs: began === undefined || type === "tool_execution_start" ? undefined : Math.round(now - began),
						textChars, renderedLines, clippedLines };
					append(ctx, { version: 2, at: Date.now(), sessionId, agent: ctx.agent,
						event: { ...event, ...evidence, capture, ...(parentSessionId ? { parentSessionId } : {}) } });
				} catch { drop(ctx, "non-serializable event"); }
			});
		}
		pi.on("agent_end", () => uploads);
		pi.on("session_shutdown", async (_event, ctx) => { await uploads; stop(ctx); });
		return;
	}

	// OMP strips the traced `i` out of execution args before tool_call; execution_start exposes it separately.
	if (includeText) pi.on("tool_execution_start", (value, ctx) => {
		const event = record(value);
		if (stopped || event?.type !== "tool_execution_start" || !id(event.toolCallId)) return;
		const session = ctx.sessionManager.getSessionId();
		if (!id(session)) return;
		const call = pseudonym("call", session, event.toolCallId);
		pending.delete(call);
		observations.delete(call);
		if (!isTool(event.toolName)) return;
		const intent = metadata(event.intent, 512);
		if (!intent) return;
		if (pending.size >= MAX_PENDING) {
			const oldest = pending.keys().next();
			if (!oldest.done) pending.delete(oldest.value);
		}
		pending.set(call, { tool: event.toolName, intent });
	});

	pi.on("tool_execution_end", (value, ctx) => {
		const event = record(value);
		if (stopped || event?.type !== "tool_execution_end" || !id(event.toolCallId)) return;
		const session = ctx.sessionManager.getSessionId();
		if (!id(session)) return;
		const callId = pseudonym("call", session, event.toolCallId);
		pending.delete(callId);
		const observed = observations.get(callId);
		observations.delete(callId);
		if (!traceMode || !id(event.toolName)) return;
		// Generic tools can be ranked after tool_result. Read the completed event, not the earlier hook.
		const result = record(event.result);
		const failed = event.isError !== false || result?.isError === true;
		const tool = event.toolName;
		append(ctx, {
			version: 1, at: Date.now(), agentKind: ctx.agent.kind, callId, sessionId: pseudonym("session", session),
			tool: PUBLIC_TOOLS.includes(tool) ? tool : "other",
			...(failed ? { status: "error" } : traceSummary(tool, result?.details)),
			observation: !failed && observed?.tool === tool ? observed : undefined,
		});
	});
	for (const event of ["turn_end", "agent_end", "session_start", "session_clear", "session_switch", "session_branch"] as const) {
		pi.on(event, (_event, ctx) => {
			pending.clear();
			observations.clear();
			if (event === "agent_end" && queued) return uploads;
		});
	}
	pi.on("session_shutdown", async (_event, ctx) => {
		if (queued) await uploads;
		stop(ctx);
	});

	if (!includeText) return;
	pi.on("tool_result", (value, ctx) => {
		const result = record(value);
		if (stopped || result?.type !== "tool_result" || !id(result.toolCallId)) return;
		const session = ctx.sessionManager.getSessionId();
		if (!id(session)) return;
		const callId = pseudonym("call", session, result.toolCallId);
		const started = pending.get(callId);
		pending.delete(callId);
		const tool = result.toolName;
		const input = record(result.input);
		if (!isTool(tool) || result.isError !== false || result.parentToolCallId !== undefined || !input) return;
		const text = captureText(result.content, minChars);
		if (!text) return;
		const args = callArgs(tool, input, result.details, ctx.cwd);
		if (!args) return;
		const fallback = tool === "read" ? `Read ${args.path}` : `Find matches for ${args.pattern} in ${args.path}`;
		const intent = ((started?.tool === tool ? started.intent : undefined) ?? metadata(input.i, 512))?.trim() ?? fallback;
		const source = `${tool} ${args.path}`;
		const lines = (text.match(/\n/g)?.length ?? 0) + 1;
		const observation = { tool, intent, source, args, text, lines };
		if (traceMode) {
			if (observations.size >= MAX_PENDING) observations.delete(observations.keys().next().value!);
			observations.set(callId, observation);
		} else {
			append(ctx, { at: Date.now(), callId, sessionId: pseudonym("session", session), ...observation });
		}
	});
}
