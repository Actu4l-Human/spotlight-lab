import assert from "node:assert/strict";
import { linkSync, mkdirSync, mkdtempSync, readFileSync, readdirSync, rmSync, statSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { test } from "node:test";
import { createServer } from "node:http";
import { once } from "node:events";
import spotlightTrain from "./spotlight-train";

type Handler = Parameters<Parameters<typeof spotlightTrain>[0]["on"]>[1];
const text = "export function connect() {\n\treturn openConnection();\n}";
const file = "src/client.ts";

function fixture(enabled = true, defaultOut = false) {
	const root = mkdtempSync(join(tmpdir(), ".spotlight-train-test-"));
	const cwd = join(root, "workspace");
	const home = join(root, "profile");
	const out = join(root, "recording.jsonl");
	mkdirSync(join(cwd, "src"), { recursive: true });
	writeFileSync(join(cwd, file), text);
	const env = {
		SPOTLIGHT_TRAIN: enabled ? "1" : undefined,
		SPOTLIGHT_TRAIN_OUT: defaultOut ? undefined : out,
		SPOTLIGHT_TRAIN_MIN: "5",
		HOME: home,
		USERPROFILE: home,
	};
	const handlers = new Map<string, Handler>();
	const warnings: string[] = [];
	let session = "session-original";
	const journal: Record<string, unknown>[] = [];
	let parentSession: string | undefined;
	const ctx = {
		cwd,
		agent: { id: "Main", name: "main", kind: "main" as const, depth: 0 },
		hasUI: true,
		ui: { notify: (message: string) => warnings.push(message) },
		sessionManager: {
			getSessionId: () => session,
			getHeader: () => ({ type: "session", id: session, parentSession }),
			getLeafEntry: () => journal.at(-1),
			getEntry: (id: string) => journal[Number(id)],
		},
	};
	const emit = (type: string, fields: Record<string, unknown> = {}) => handlers.get(type)?.({ type, ...fields }, ctx);
	return {
		cwd,
		home,
		out,
		warnings,
		appendJournal(entry: Record<string, unknown>) {
			journal.push({ id: String(journal.length), parentId: journal.length ? String(journal.length - 1) : null, ...entry });
		},
		setSession(id: string, parent?: string) { session = id; parentSession = parent; journal.length = 0; },
		asSub() { Object.assign(ctx.agent, { kind: "sub", id: "0-Explore", name: "explore", parentId: "Main" }); },
		load(mode?: "spotlight" | "full", includeText = false, url?: string, token?: string) {
			const config = { ...env, SPOTLIGHT_TRAIN: mode ?? env.SPOTLIGHT_TRAIN, SPOTLIGHT_TRAIN_TEXT: includeText ? "1" : undefined,
				SPOTLIGHT_TRAIN_URL: url, SPOTLIGHT_COLLECTOR_TOKEN: token,
				SPOTLIGHT_TASK_ID: "experiment-1", SPOTLIGHT_REPO_ID: "workspace-a", SPOTLIGHT_OMP_VERSION: "19.8.4" };
			const previous = Object.keys(config).map(key => [key, process.env[key]] as const);
			try {
				for (const [key, value] of Object.entries(config)) {
					if (value === undefined) delete process.env[key];
					else process.env[key] = value;
				}
				spotlightTrain({ on: (type, handler) => { handlers.set(type, handler); } });
			} finally {
				for (const [key, value] of previous) {
					if (value === undefined) delete process.env[key];
					else process.env[key] = value;
				}
			}
		},
		emit,
		start(intent: string, fields: Record<string, unknown> = {}) {
			emit("tool_execution_start", { toolCallId: "call-original", toolName: "read", args: { path: file }, intent, ...fields });
		},
		result(fields: Record<string, unknown> = {}) {
			emit("tool_result", {
				toolCallId: "call-original",
				toolName: "read",
				input: { path: file },
				content: [{ type: "text", text }],
				details: { resolvedPath: join(cwd, file) },
				isError: false,
				...fields,
			});
		},
		rows(path = out) {
			return readFileSync(path, "utf8").trimEnd().split("\n").map(line => JSON.parse(line));
		},
		close() {
			try { emit("session_shutdown"); }
			finally { rmSync(root, { recursive: true, force: true }); }
		},
	};
}

const testToken = "synthetic-observer-fixture-only-0001";

test("full captures preserve original and completed events including subagent identity and errors", () => {
	const f = fixture();
	try {
		f.load("full");
		f.start("main request");
		f.asSub();
		f.setSession("child-session");
		f.start("Inspect /project/code", { toolName: "custom_tool" });
		const content = [{ type: "text", text: "x".repeat(150000) }];
		f.result({ toolName: "custom_tool", content });
		f.emit("tool_execution_end", { toolName: "custom_tool", toolCallId: "call-original", result: { content: [], details: { spotlight: { request: { said: "context" } } } }, isError: true });
		const rows = f.rows();
		assert.deepEqual(rows.map(r => r.agent.kind), ["main", "sub", "sub", "sub"]);
		assert.equal(rows[1].event.intent, "Inspect /project/code");
		assert.equal(rows[1].agent.parentId, "Main");
		const captures = rows.map(row => row.event.capture);
		assert.deepEqual(captures.map(c => c.sequence), [1, 2, 3, 4]);
		assert.equal(new Set(captures.map(c => c.runId)).size, 1);
		assert.equal(captures[1].taskId, "experiment-1");
		assert.equal(captures[2].repoId, "workspace-a");
		assert.equal(captures[2].ompVersion, "19.8.4");
		assert.equal(captures[2].textChars, 150000);
		assert.ok(captures[3].elapsedMs >= 0);
		assert.equal(rows[1].sessionId, "child-session");
		assert.equal(rows[1].event.spotlightAnchorReason, undefined);
		assert.equal(rows[1].event.parentSessionId, undefined);
		assert.deepEqual(rows[2].event.content, content);
		assert.equal(rows[2].event.spotlightAnchorReason, "no_trace");
		assert.equal(rows[3].event.result.details.spotlight.request.said, "context");
		assert.equal(rows[3].event.isError, true);
		assert.equal(rows[3].event.spotlightAnchorReason, "failure");
	} finally { f.close(); }
});

test("full captures record only canonical parent session IDs, not paths or agent IDs", () => {
	const f = fixture();
	try {
		f.load("full");
		const parentId = "019abcde-f000-7000-8000-000000000001";
		f.asSub();
		f.setSession("child-id", parentId);
		f.start("linked session");
		f.setSession("child-id", `C:/sessions/${parentId}.jsonl`);
		f.result();
		f.setSession("child-id", "Main");
		f.result();
		const rows = f.rows();
		assert.deepEqual(rows.map(row => row.event.parentSessionId), [parentId, undefined, undefined]);
		assert.ok(rows.every(row => !("parentSessionId" in row) && !("rootSessionId" in row.event)));
	} finally { f.close(); }
});

const shapedText = "head\n… [2-3]\nshortened …[+300 chars: line 4]\ntail";
const shapedTrace = {
	tool: "grep", steps: ["window", "lines"], inChars: 380, outChars: shapedText.length,
	inTokens: 125, outTokens: 18, savedTokens: 107,
	original: { url: "local://12.log", start: 1, lines: 5, heat: "0-369", map: [1, [2, 3], 4, 5] },
};
const shapeJournal = {
	type: "custom", customType: "spotlight:shape",
	data: { toolCallId: "call-original", tool: "grep", inChars: shapedTrace.inChars, outChars: shapedTrace.outChars,
		spotlight: { calls: 1, failures: 0 }, stats: { spotlightItems: 4 } },
};

test("no-op and missing original stay distinct with overlapping controls", () => {
	const f = fixture();
	try {
		f.load("full");
		for (const steps of [["none"], ["window"]]) f.result({ details: { spotlight: {
			tool: "read", steps, savedTokens: 0, scoreFree: true, holdout: true, inChars: 100, outChars: 95,
		} } });
		const events = f.rows().map(row => row.event);
		assert.deepEqual(events.map(e => e.spotlightAnchorReason), ["unchanged", "no_original"]);
		assert.deepEqual(events[0].spotlightProcessing, { noSteps: true, scoreFree: true, holdout: true,
			gated: false, hasOriginal: false, hasRankingMetadata: false, sizeChanged: true });
	} finally { f.close(); }
});

test("full mode records same-call candidate anchors without mistaking gaps or capped rows for original text", () => {
	const f = fixture();
	try {
		f.load("full");
		f.appendJournal(shapeJournal);
		f.appendJournal({ type: "message" });
		f.result({ toolName: "grep", content: [{ type: "text", text: shapedText }], details: { spotlight: shapedTrace } });
		const [row] = f.rows();
		assert.equal(row.event.spotlightAnchorReason, "eligible");
		assert.equal(row.event.capture.clippedLines, 1);
		assert.equal(row.event.capture.renderedLines, 4);
		assert.deepEqual(row.event.spotlightOriginal, {
			requests: 1, failedRequests: 0, items: 4, candidateAnchors: [[0, 0], [3, 3]],
		});
	} finally { f.close(); }
});

test("full mode classifies rejected anchors without dropping corroborated request counts", () => {
	const f = fixture();
	try {
		f.load("full");
		const result = { content: [{ type: "text", text: shapedText }], details: { spotlight: shapedTrace } };
		const end = (id: string, trace: Record<string, unknown> = shapedTrace, observed = shapedText, toolName = "grep") => f.emit("tool_execution_end", {
			toolName, toolCallId: id, isError: false,
			result: { ...result, content: [{ type: "text", text: observed }], details: { spotlight: trace } },
		});
		const journal = (toolCallId: string, fields: Record<string, unknown> = {}) => f.appendJournal({ ...shapeJournal, data: {
			...shapeJournal.data, toolCallId, ...fields,
		} });
		const original = (fields: Record<string, unknown>) => ({ ...shapedTrace, original: { ...shapedTrace.original, ...fields } });
		end("no-original", { ...shapedTrace, original: undefined });
		end("unattested", original({ url: "https://example.invalid/do-not-fetch" }));
		journal("mismatch", { outChars: 0 }); end("mismatch");
		journal("held-out", { holdout: true }); end("held-out");
		journal("score-free", { scoreFree: true }); end("score-free");
		journal("failed", { spotlight: { calls: 1, failures: 1 } }); end("failed");
		journal("multi", { spotlight: { calls: 2, failures: 0 } }); end("multi");
		journal("windowed", { tool: "read" }); end("windowed", { ...original({ windows: [{}] }), tool: "read" }, shapedText, "read");
		journal("path", { tool: "read" }); end("path", { ...original({ path: file }), tool: "read" }, shapedText, "read");
		journal("different-text"); end("different-text", shapedTrace, `${shapedText}\npost-processing`);
		journal("invalid-map"); end("invalid-map", original({ map: [1, 2, 2, 5] }));
		journal("truncated-map"); end("truncated-map", original({ map: [1, [2, 3], 4] }));
		journal("invalid-heat"); end("invalid-heat", original({ heat: "0-36\n" }));
		journal("truncated-heat"); end("truncated-heat", original({ lines: 5001 }));
		journal("missing-wire-item"); end("missing-wire-item", original({ heat: "0-36" }));
		journal("no-candidates"); end("no-candidates", original({ map: [null, [1, 3], 4, null] }));
		const oneRequest = { requests: 1, failedRequests: 0, items: 4 };
		const rows = f.rows();
		assert.deepEqual(rows.map(row => row.event.spotlightAnchorReason), [
			"no_original", "journal_missing", "journal_mismatch", "holdout", "score_free", "failure", "multiple_requests",
			"windowed_read", "path_read", "invalid_map", "invalid_map", "truncated_map", "invalid_heat", "truncated_heat", "invalid_heat", "none",
		]);
		assert.deepEqual(rows.map(row => row.event.spotlightOriginal), [
			undefined, undefined, undefined, oneRequest, oneRequest, { ...oneRequest, failedRequests: 1 }, { ...oneRequest, requests: 2 },
			oneRequest, oneRequest, oneRequest, oneRequest, oneRequest, oneRequest, oneRequest, oneRequest, oneRequest,
		]);
	} finally { f.close(); }
});

test("standard trace mode includes subagent outcomes", () => {
	const f = fixture();
	try {
		f.load("spotlight"); f.asSub();
		f.emit("tool_execution_end", { toolCallId: "sub-call", toolName: "grep", result: {}, isError: false });
		const [row] = f.rows();
		assert.equal(row.agentKind, "sub");
		assert.ok(!JSON.stringify(row).includes("spotlightAnchorReason"));
	} finally { f.close(); }
});

test("invalid remote configuration fails closed instead of writing local copies", async () => {
	for (const [url, token] of [
		["", testToken], ["http://example.org/v1/observations", testToken], ["file:///v1/observations", testToken],
		["https://user:password@example.org/v1/observations", testToken], ["https://example.org/v1/spotlight", testToken],
		["https://example.org/v1/observations?key=1", testToken], ["https://example.org/v1/observations", "short"],
	]) {
		const f = fixture();
		try {
			f.load(undefined, false, url, token);
			f.result();
			await f.emit("session_shutdown");
			assert.throws(() => statSync(f.out), { code: "ENOENT" });
			assert.equal(f.warnings.length, 1);
			assert.ok(!f.warnings.join().includes(testToken));
		} finally { f.close(); }
	}
});

test("full delivery drains a burst, skips rejected rows and accepts new calls after overflow", async () => {
	const f = fixture();
	const accepted: string[] = [];
	const server = createServer(async (req, res) => {
		let data = "";
		for await (const part of req) data += part;
		const id = JSON.parse(data).event.toolCallId;
		const status = id === "5" ? 413 : id === "6" ? 400 : 204;
		if (status === 204) accepted.push(id);
		res.writeHead(status).end();
	});
	server.listen(0, "127.0.0.1");
	try {
		await once(server, "listening");
		const address = server.address();
		assert.ok(address && typeof address === "object");
		f.load("full", false, `http://127.0.0.1:${address.port}/v1/observations`, testToken);
		const send = (id: string) => f.emit("tool_result", { toolName: "read", toolCallId: id });
		for (let i = 0; i < 260; i++) send(String(i));
		await f.emit("agent_end");
		send("later");
		await f.emit("session_shutdown");
		assert.deepEqual(accepted, [...Array.from({length: 256}, (_, i) => String(i)).filter(id => !["5", "6"].includes(id)), "later"]);
		assert.ok(f.warnings.some(message => message.includes("dropped")));
	} finally { server.close(); f.close(); }
});

test("remote observations drain in order, with no redirect, retries or disk fallback on failure", async () => {
	const f = fixture();
	const requests: string[] = [];
	const server = createServer((req, res) => {
		requests.push(req.url!);
		req.resume();
		res.writeHead(307, { Location: "/elsewhere" }).end();
	});
	server.listen(0, "127.0.0.1");
	try {
		await once(server, "listening");
		const address = server.address();
		assert.ok(address && typeof address === "object");
		f.load("spotlight", false, `http://127.0.0.1:${address.port}/v1/observations`, testToken);
		for (const id of ["first", "second"]) {
			assert.equal(f.emit("tool_execution_end", { toolCallId: id, toolName: "grep", isError: false, result: {} }), undefined);
		}
		await f.emit("session_shutdown");
		assert.deepEqual(requests, ["/v1/observations"]);
		assert.equal(f.warnings.length, 1);
		assert.throws(() => statSync(f.out), { code: "ENOENT" });
	} finally { server.close(); f.close(); }
});

const upstream = {
	tool: "read", steps: ["window"], inTokens: 1500, outTokens: 400, plainTokens: 1400, savedTokens: 1000,
	request: { model: "whiskers-latest", thinking: "low", intent: "private-intent", task: "private-task", said: "private-message", commands: ["private-command"], source: "private-path", probe: "private-probe" },
	original: { url: "local://123.log", lines: 3, start: 1, path: "private-path", heat: "9-0", why: "asb", kept: [[1, 2]], rank: { values: ["zz0000"], parts: ["Spotlight"] } },
};

test("trace observer captures final upstream decisions, not prompts, raw results or custom tool names", () => {
	const f = fixture();
	try {
		f.load("spotlight");
		f.start("private-intent"); f.result();
		const end = (toolName: string, details: unknown) => f.emit("tool_execution_end", {
			toolName, toolCallId: "call-original", isError: false, result: { details, content: [{ type: "text", text }] },
		});
		assert.equal(end("read", { spotlight: upstream }), undefined);
		end("private-mcp", { spotlight: { ...upstream, tool: "private-mcp", scoreFree: true, holdout: true } });
		end("bash", {});
		const rows = f.rows();
		assert.deepEqual(rows.map(row => row.status), ["ranked", "score-free", "untraced"]);
		assert.equal(rows[0].spotlight.model, "whiskers-latest");
		assert.equal(rows[0].spotlight.savedTokens, 1000);
		assert.equal(rows[0].spotlight.heat, "9-0");
		assert.equal(rows[0].spotlight.why, "asb");
		assert.equal(rows[1].spotlight.holdout, true);
		assert.doesNotMatch(JSON.stringify(rows), /private-|call-original|session-original|local:\/\/|openConnection|client\.ts/);
	} finally { f.close(); }
});

test("explicit text capture joins approved observations only, keeps upstream state private and skips sensitive results", () => {
	const f = fixture();
	try {
		f.load("spotlight", true);
		const finish = () => f.emit("tool_execution_end", { toolName: "read", toolCallId: "call-original", isError: false,
			result: { details: { spotlight: upstream } } });
		f.start("Find connection"); f.result(); finish();
		f.result({ content: [{type: "text", text: "API_KEY=fixture-must-not-appear"}] }); finish();
		f.result(); f.emit("session_switch"); finish();
		const rows = f.rows();
		assert.equal(rows.length, 3);
		assert.equal(rows[0].observation.text, text);
		assert.equal(rows[0].observation.intent, "Find connection");
		assert.equal(rows[1].observation, undefined);
		assert.equal(rows[2].observation, undefined);
		assert.doesNotMatch(JSON.stringify(rows), /private-task|private-message|private-command|fixture-must-not-appear/);
	} finally { f.close(); }
});

test("loading alone does not record even with an output path configured", () => {
	const f = fixture(false);
	try {
		f.load();
		f.result();
		assert.throws(() => statSync(f.out), { code: "ENOENT" });
	} finally { f.close(); }
});

test("default capture is outside the workspace and owner-only on POSIX", () => {
	const f = fixture(true, true);
	try {
		f.load();
		f.result();
		const dir = join(f.home, ".omp", "spotlight-training");
		const paths = readdirSync(dir);
		assert.equal(paths.length, 1);
		const path = join(dir, paths[0]);
		assert.equal(f.rows(path)[0].text, text);
		assert.deepEqual(readdirSync(f.cwd), ["src"]);
		if (process.platform !== "win32") {
			assert.equal(statSync(dir).mode & 0o077, 0);
			assert.equal(statSync(path).mode & 0o077, 0);
		}
	} finally { f.close(); }
});

test("custom destinations in checkouts are rejected before capture", () => {
	const f = fixture();
	try {
		mkdirSync(join(f.cwd, "..", ".git"));
		f.load("spotlight");
		f.emit("tool_execution_end", { toolName: "read", toolCallId: "a", isError: false, result: {} });
		assert.throws(() => statSync(f.out), { code: "ENOENT" });
		assert.equal(f.warnings.length, 1);
	} finally { f.close(); }
});

test("absolute locations in optional intent metadata use the safe relative fallback", () => {
	const f = fixture();
	try {
		f.load("spotlight", true);
		for (const location of ["Z:/Client/private.ts", "/opt/client/file.ts", "\\\\server\\client\\file.ts"]) {
			f.start(`Inspect ${location}`); f.result();
			f.emit("tool_execution_end", { toolName: "read", toolCallId: "call-original", isError: false, result: {} });
		}
		assert.deepEqual(f.rows().map(row => row.observation.intent), Array(3).fill("Read src/client.ts"));
	} finally { f.close(); }
});

test("default destination never places captures in another Git checkout", () => {
	const f = fixture(true, true);
	try {
		mkdirSync(join(f.home, ".git"), { recursive: true });
		f.load();
		f.result();
		assert.throws(() => statSync(join(f.home, ".omp")), { code: "ENOENT" });
		assert.match(f.warnings.join("\n"), /capture file/);
	} finally { f.close(); }
});

test("pairs traced intent with effective call arguments and pseudonymous session metadata", () => {
	const f = fixture();
	try {
		f.load();
		f.start("Locate connection factory: Find the helper called by connect");
		f.result({ input: { path: `${file}:22-26:raw`, token: "fixture-must-not-appear", format: { private: true } } });
		f.result({ toolCallId: "other-call" });
		f.setSession("another-original-session");
		f.result();
		const [first, second, third] = f.rows();
		assert.equal(first.intent, "Locate connection factory: Find the helper called by connect");
		assert.deepEqual(first.args, { path: "src/client.ts:22-26:raw" });
		assert.equal(first.source, "read src/client.ts:22-26:raw");
		assert.equal(first.lines, 3);
		assert.equal(second.intent, "Read src/client.ts");
		assert.equal(second.sessionId, first.sessionId);
		assert.notEqual(second.callId, first.callId);
		assert.notEqual(third.sessionId, first.sessionId);
		assert.notEqual(third.callId, first.callId);
		assert.doesNotMatch(JSON.stringify(first), /session-original|call-original|fixture-must-not-appear/);
	} finally { f.close(); }
});

test("malformed, sensitive, nonlocal, nested, mixed-media and oversized results are not persisted", () => {
	const f = fixture();
	try {
		f.load();
		const secret = [{ type: "text", text: 'const API_KEY = "fake-key-value";' }];
		const alias = "src/alias.ts";
		const privateTarget = join(f.cwd, "src", ".env");
		writeFileSync(privateTarget, text);
		linkSync(privateTarget, join(f.cwd, alias));
		const ignored = [
			{ isError: undefined }, { isError: true }, { toolCallId: 7 }, { input: null },
			{ toolName: "bash" }, { toolName: "eval" }, { toolName: "edit" }, { parentToolCallId: "parent" },
			{ input: { path: "src/.env:3-4" } }, { input: { path: "https://example.invalid/src/client.ts" } },
			{ input: { path: "local://7.log" } }, { input: { path: "../workspace/src/client.ts" } },
			{ input: { path: "src/client.ts;src/private.ts" } }, { details: { resolvedPath: "outside" } },
			{ input: { path: alias }, details: { resolvedPath: join(f.cwd, alias) } },
			{ content: secret }, { content: [{ type: "text", text: 42 }] },
			{ content: [{ type: "text", text: 'const APP_TOKEN = "fake-value";' }] },
			{ content: [{ type: "text", text }, { type: "image", data: "AA==", mimeType: "image/png" }] },
			{ content: [{ type: "text", text: "a line\n".repeat(2400) }] },
		];
		for (const fields of ignored) f.result(fields);
		assert.throws(() => statSync(f.out), { code: "ENOENT" });
		f.result();
		assert.equal(f.rows().length, 1);
		assert.equal(f.rows()[0].text, text);
	} finally { f.close(); }
});

test("grep requires a named safe matched file and keeps only ranking-relevant arguments", () => {
	const f = fixture();
	try {
		f.load();
		const fields = {
			toolName: "grep",
			input: { path: file, pattern: " connect\\( ", case: false, gitignore: true, skip: 1, private: "never" },
			details: { files: [file], cwd: f.cwd },
		};
		f.result({ ...fields, details: { files: [".env"], cwd: f.cwd } });
		f.result({ ...fields, input: { path: "src/**", pattern: "connect" } });
		f.result({ ...fields, input: { path: file, pattern: "Authorization: Bearer fake-test-value" } });
		f.result(fields);
		const [row] = f.rows();
		assert.match(row.intent, /Find matches for .*connect/);
		assert.deepEqual(row.args, { path: file, pattern: " connect\\( ", case: false, skip: 1 });
		assert.equal(f.rows().length, 1);
	} finally { f.close(); }
});

test("skipped, failed, mismatched and abandoned calls cannot supply stale intent", () => {
	const f = fixture();
	try {
		f.load();
		for (const finish of [
			() => f.result({ content: [{ type: "text", text: "x" }] }),
			() => f.result({ isError: true }),
			() => f.result({ toolName: "bash" }),
			() => f.emit("tool_execution_end", { toolCallId: "call-original", toolName: "read", result: {}, isError: true }),
			() => f.emit("turn_end"),
			() => f.emit("session_switch"),
		]) {
			f.start("Stale intent should not survive");
			finish();
			f.result();
		}
		f.start("Authorization: Bearer fake-test-value");
		f.result();
		assert.deepEqual(f.rows().map(row => row.intent), Array(7).fill("Read src/client.ts"));
	} finally { f.close(); }
});

test("existing output is unchanged and failure is surfaced without values or repeats", () => {
	const f = fixture();
	try {
		writeFileSync(f.out, "existing data");
		f.load();
		f.result();
		f.result();
		assert.equal(readFileSync(f.out, "utf8"), "existing data");
		assert.equal(f.warnings.length, 1);
		assert.match(f.warnings[0], /Spotlight training recorder/i);
		assert.ok(!f.warnings[0].includes(f.out));
		assert.ok(!f.warnings[0].includes(text));
	} finally { f.close(); }
});

test("capture stops at its byte cap without writing a partial row", () => {
	const f = fixture();
	try {
		f.load();
		const content = [{ type: "text", text: "é benign source line\n".repeat(750) }];
		for (let index = 0; index < 1200; index++) f.result({ content });
		assert.match(f.warnings.join("\n"), /16 MiB/);
		const size = statSync(f.out).size;
		assert.ok(size <= 16 * 1024 * 1024);
		assert.equal(f.rows().at(-1).text, content[0].text);
		f.result();
		assert.equal(statSync(f.out).size, size);
	} finally { f.close(); }
});
