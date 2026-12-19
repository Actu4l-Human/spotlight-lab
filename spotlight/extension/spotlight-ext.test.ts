import assert from "node:assert/strict";
import { existsSync, mkdirSync, mkdtempSync, readFileSync, rmSync, symlinkSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { test } from "node:test";
import spotlight from "./spotlight-ext";

const search = Array.from({ length: 48 }, (_, i) => `*${900 + i}| ${i === 22 ? "exceptional" : i === 32 ? "unusual" : "ordinary"} ${"sample code ".repeat(12)}`).join("\n");
const tools = ["grep", "read", "bash"];
function fixture(config: Record<string, unknown> = {}, enabled = true, verify = true) {
	const root = mkdtempSync(join(tmpdir(), "spotlight-case-"));
	const cwd = join(root, "repo");
	const spillDir = join(root, "spills");
	mkdirSync(cwd);
	const entries: Record<string, unknown>[] = [];
	const handlers = new Map<string, Parameters<Parameters<typeof spotlight>[0]["on"]>[1]>();
	let session = "session-test";
	let failJournal = false;
	const ctx = { cwd, agent: { kind: "main" }, sessionManager: { getSessionId: () => session, getLeafId: () => "root" } };
	function load() {
		handlers.clear();
		const env = { SPOTLIGHT_EXT: enabled ? "1" : "0", SPOTLIGHT_EXT_CONFIG: JSON.stringify({ spillDir, ...config }), PI_SPOTLIGHT_EXPERIMENT: "false" };
		const old = Object.keys(env).map(key => [key, process.env[key]] as const);
		try {
			Object.assign(process.env, env);
			spotlight({
				on: (type, handler) => { handlers.set(type, handler); },
				appendEntry(type, data) { assert.equal(type, "stencil.spotlight"); if (failJournal) throw Error("journal failed"); entries.push(data); },
				getActiveTools: () => tools,
			});
		} finally {
			for (const [key, value] of old) {
				if (value === undefined) delete process.env[key]; else process.env[key] = value;
			}
		}
	}
	function emit(type: string, fields: Record<string, unknown> = {}) {
		return handlers.get(type)?.({ type, ...fields }, ctx);
	}
	function check(allow: boolean) {
		const prompt = emit("before_agent_start", { systemPrompt: [] });
		assert.ok(prompt && "systemPrompt" in prompt);
		const path = /Spotlight recovery check: read (.+):1-1:raw/.exec(prompt.systemPrompt.join("\n"))?.[1];
		assert.ok(path);
		result("probe", allow ? readFileSync(path, "utf8") : "denied", { toolName: "read", input: { path: `${path}:1-1:raw` }, details: { resolvedPath: path }, isError: !allow });
	}
	load();
	if (enabled && verify) { check(true); entries.length = 0; }
	function start(toolCallId: string, intent: string, toolName = "grep") { emit("tool_execution_start", { toolCallId, toolName, intent }); }
	function result(toolCallId: string, text = search, fields: Record<string, unknown> = {}) {
		const response = emit("tool_result", { toolCallId, toolName: "grep", input: { path: "source.ts", pattern: "ordinary" },
			isError: false, content: [{ type: "text", text }], details: { files: ["source.ts"], truncated: false }, ...fields });
		if (!response || !("content" in response)) return;
		assert.deepEqual(Object.keys(response), ["content"]);
		return response.content[0].text as string;
	}
	return { start, result, emit, check, cwd, spillDir, entries, ctx, disableJournal() { failJournal = true; },
		switchSession() { session = "other"; emit("session_switch"); check(true); },
		reload() { emit("session_shutdown"); load(); emit("session_start"); check(true); },
		close() { emit("session_shutdown"); rmSync(root, { recursive: true, force: true }); } };
}

function spill(output: string | undefined): string {
	assert.ok(output);
	const path = output.match(/\[cut: (.+)\]$/)?.[1];
	assert.ok(path);
	return path;
}

test("passive upstream recording suppresses the local shaper even if both are requested", () => {
	const old = process.env.SPOTLIGHT_TRAIN;
	try {
		process.env.SPOTLIGHT_TRAIN = "spotlight";
		const f = fixture({}, true, false);
		try {
			assert.equal(f.emit("before_agent_start", { systemPrompt: [] }), undefined);
			assert.equal(f.result("passive"), undefined);
			assert.equal(existsSync(f.spillDir), false);
		} finally { f.close(); }
	} finally {
		if (old === undefined) delete process.env.SPOTLIGHT_TRAIN;
		else process.env.SPOTLIGHT_TRAIN = old;
	}
});

test("unverified or denied native recovery leaves results intact", () => {
	const f = fixture({}, true, false);
	try {
		assert.equal(f.result("early"), undefined);
		assert.equal(existsSync(f.spillDir), false);
		f.check(false);
		assert.equal(f.result("denied"), undefined);
		assert.equal(f.entries.at(-1)?.reason, "recovery-unverified");
	} finally { f.close(); }
});

test("failed, partial and oversized UTF-8 program output stays verbatim", () => {
	const f = fixture({ tools });
	try {
		const shell = (text: string, details: Record<string, unknown>) => f.result("sh", text, { toolName: "bash", input: { command: "test" }, details });
		for (const details of [{exitCode: 1}, {timedOut: true}, {outputIncomplete: true}, {meta: {minimized: {artifactId: "1"}}}, {meta: {truncation: {artifactId: "2"}}}]) {
			assert.equal(shell(search.repeat(2), details), undefined);
		}
		assert.equal(shell("界".repeat(1366), {}), undefined);
		assert.equal(f.entries.at(-1)?.reason, "oversized-line");
		const safe = "A".repeat(4095) + "\n";
		assert.equal(readFileSync(spill(shell(safe, {})), "utf8"), safe);
	} finally { f.close(); }
});

test("disabled or unsafe results stay verbatim and create no result spills", () => {
	const disabled = fixture({}, false);
	try { assert.equal(disabled.result("d"), undefined); assert.equal(disabled.entries.length, 0); } finally { disabled.close(); }
	const f = fixture({ tools });
	try {
		assert.equal(f.result("small", "short"), undefined);
		for (const fields of [
			{ isError: true }, { content: [] }, { content: [{ type: "image" }] },
			{ toolName: "task" }, { parentToolCallId: "internal" }, { details: { truncated: true } },
			{ details: { truncation: { truncated: true } } }, { details: { artifactId: 1 } },
			...['local://1.log', 'skill://name', 'file.ts:raw', 'file.ts:1-20', 'AGENTS.md'].map(path => ({ toolName: "read", input: { path } })),
		]) assert.equal(f.result("pass", search, fields), undefined);
		for (const notice of ["[cut: local://1.log]", "[123 more lines in file. Use :88- to continue]", "… [lines 2-99]", "Showing files 1-5 of 8. Use skip=5 for the next page."]) {
			assert.equal(f.result("notice", `${search}\n${notice}`), undefined);
		}
		assert.ok(f.entries.every(row => !row.spillId));
	} finally { f.close(); }
});

test("grep preserves interleaved intents, exact recovery, original source rows and metadata privacy", () => {
	const f = fixture();
	try {
		const guidance = f.emit("before_agent_start", { systemPrompt: ["existing policy"] });
		assert.ok(guidance && "systemPrompt" in guidance);
		assert.equal(guidance.systemPrompt[0], "existing policy");
		assert.match(guidance.systemPrompt.join(" "), /:raw/);
		f.start("a", "exceptional"); f.start("b", "unusual");
		const a = f.result("a")!;
		const b = f.result("b")!;
		assert.match(a, /\*922\| exceptional/); assert.match(b, /\*932\| unusual/);
		assert.ok(a.length <= 2600);
		const path = spill(a);
		assert.notEqual(spill(b), path);
		assert.equal(readFileSync(path, "utf8"), search);
		const row = f.entries[0];
		assert.equal(row.inChars, search.length); assert.equal(row.outChars, a.length);
		assert.ok(Array.isArray(row.omitted) && row.omitted.length > 0);
		assert.equal(f.entries[1].rerunOf, row.spillId);
		assert.doesNotMatch(JSON.stringify(f.entries), /ordinary|source\.ts|exceptional|sample code|session-test/);
		f.reload();
		for (const spec of [path, `${path}:10-12:raw`, `${path}:raw:9-12`]) {
			assert.equal(f.result("recover", search, { toolName: "read", input: { path: spec } }), undefined);
			assert.equal(f.entries.at(-1)?.recoveryOf, row.spillId);
		}
		rmSync(path);
		f.result("missing", "not found", { toolName: "read", input: { path }, isError: true });
		assert.equal(f.entries.at(-1)?.reason, "recovery-unavailable");
		assert.equal(f.result("after-failure"), undefined);
		assert.equal(f.entries.at(-1)?.reason, "recovery-unverified");
	} finally { f.close(); }
});

test("only delivered rows collapse, scoped to source, branch, session and generation", () => {
	const f = fixture();
	try {
		function run(id: string, file = "source.ts") {
			f.start(id, "exceptional");
			return f.result(id, search, { input: { path: file, pattern: "ordinary" }, details: { files: [file], truncated: false } })!;
		}
		assert.doesNotMatch(run("1"), /↺/);
		assert.match(run("2"), /↺/);
		assert.doesNotMatch(run("3", "different.ts"), /↺/);
		for (const event of ["session_compact", "auto_compaction_end", "session_tree", "session_branch", "session_clear"]) {
			f.emit(event); assert.doesNotMatch(run(event), /↺/);
		}
		f.result("write", "ok", { toolName: "edit" }); assert.doesNotMatch(run("4"), /↺/);
		f.switchSession(); assert.doesNotMatch(run("5"), /↺/);
		f.reload(); assert.doesNotMatch(run("6"), /↺/);
	} finally { f.close(); }
});

test("a canceled or skipped call cannot leak intent into a later call", () => {
	const f = fixture();
	try {
		for (const end of ["tool_execution_end", "turn_end", "agent_end", "tool_result"]) {
			f.start(end, "exceptional");
			if (end === "tool_result") f.result(end, "skip"); else f.emit(end, { toolCallId: end });
			const out = f.result(end, search, { input: { pattern: "unusual", path: "source.ts" } })!;
			assert.match(out, /\*932\| unusual/);
		}
	} finally { f.close(); }
});

test("read and bash are opt-in; aliases and ranges never recurse, journal failures are nonfatal", () => {
	const f = fixture({ tools });
	try {
		const file = join(f.cwd, "body.txt"); writeFileSync(file, search);
		const read = (path: string) => f.result("read", search, { toolName: "read", input: { path }, details: { resolvedPath: path } });
		const path = spill(read(file));
		assert.equal(read(path), undefined);
		if (process.platform !== "win32") {
			const alias = join(f.cwd, "alias.txt"); symlinkSync(path, alias); assert.equal(read(alias), undefined);
		}
		f.disableJournal();
		const log = `${search}\n${search}\nfinal message`;
		const output = f.result("shell", log, { toolName: "bash", input: { command: "test" }, details: { exitCode: 0 } })!;
		assert.match(output, /final message/); assert.equal(readFileSync(spill(output), "utf8"), log);
	} finally { f.close(); }
});

test("advisors and upstream Spotlight bypass; concurrent calls do not collapse pending results", () => {
	const f = fixture();
	try {
		f.ctx.agent.kind = "sub";
		assert.equal(f.result("advisor"), undefined);
		f.ctx.agent.kind = "main";
		f.start("a", "exceptional"); f.start("b", "exceptional");
		assert.doesNotMatch(f.result("a")!, /↺/);
		assert.doesNotMatch(f.result("b")!, /↺/);
		assert.equal(f.result("trace", search, { details: { spotlight: { steps: [] } } }), undefined);
		assert.equal(f.result("after-trace"), undefined);
	} finally { f.close(); }
});

test("source re-reads are independent of OMP's superseded read history", () => {
	const f = fixture({ tools });
	try {
		const path = join(f.cwd, "source.txt"); writeFileSync(path, search);
		for (const id of ["one", "two"]) {
			f.start(id, "exceptional", "read");
			const output = f.result(id, search, { toolName: "read", input: { path }, details: { resolvedPath: path } })!;
			assert.match(output, /exceptional/); assert.doesNotMatch(output, /↺/);
		}
	} finally { f.close(); }
});

test("wildcard supports search, program, report and arbitrary extension results", () => {
	const f = fixture({ tools: ["*"] });
	try {
		for (const toolName of ["eval", "find", "glob", "task", "wait", "edit", "write", "ast_edit", "lsp", "web_search", "mcp__docs__query", "constructor"]) {
			const searchTool = ["find", "glob"].includes(toolName);
			const report = ["task", "wait", "edit", "write", "ast_edit"].includes(toolName);
			const text = `${"ordinary entry with context\n".repeat(300)}# src/\n## index.ts\nexceptional middle\n${"other entry with context\n".repeat(300)}`;
			f.start(toolName, "exceptional", toolName);
			const output = f.result(toolName, text, { toolName, input: {}, details: {} })!;
			assert.ok(output && output.length <= (searchTool ? 2600 : report ? 12000 : toolName === "eval" ? 7800 : 3900), toolName);
			assert.match(output, /# src\/\n## index.ts\nexceptional middle/);
			assert.equal(readFileSync(spill(output), "utf8"), text);
		}
	} finally { f.close(); }
});

test("mixed eval results retain media and recover joined text in original order", () => {
	const f = fixture({ tools: ["eval"], budget: { program: 2600 } });
	try {
		const image = { type: "image", data: "fixture" };
		const audio = { type: "audio", data: "sample" };
		const content = [image, { type: "text", text: search }, audio, { type: "text", text: "tail" }];
		const reply = f.emit("tool_result", { toolName: "eval", toolCallId: "multi", input: {}, content, isError: false });
		assert.ok(reply && "content" in reply);
		assert.deepEqual(reply.content.map(part => part.type), ["image", "text", "audio"]);
		assert.equal(reply.content[0], image); assert.equal(reply.content[2], audio);
		assert.equal(readFileSync(spill(reply.content[1].text as string), "utf8"), `${search}\ntail`);
		assert.equal(f.result("unlisted", search, { toolName: "task" }), undefined);
		assert.equal(f.result("nested", search, { toolName: "eval", parentToolCallId: "x" }), undefined);
	} finally { f.close(); }
});

test("quota failures never publish or seed seen state", () => {
	const f = fixture({ maxBytes: 100 });
	try {
		for (const id of ["x", "y"]) { f.start(id, "exceptional"); assert.equal(f.result(id), undefined); }
		assert.equal(f.entries.at(-1)?.reason, "storage-failed");
		assert.ok(f.entries.every(row => !row.spillId));
	} finally { f.close(); }
});
