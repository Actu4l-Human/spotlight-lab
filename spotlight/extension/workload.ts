// Run: bun spotlight/extension/workload.ts [--shaper path/to/spotlight-ext.ts]
import assert from "node:assert/strict";
import { spawnSync } from "node:child_process";
import { mkdirSync, mkdtempSync, readFileSync, realpathSync, writeFileSync } from "node:fs";
import { rm } from "node:fs/promises";
import { setTimeout as delay } from "node:timers/promises";
import { tmpdir } from "node:os";
import { basename, dirname, join, resolve } from "node:path";
import { fileURLToPath } from "node:url";
import { checkSpill, corpus, prompt, tools, workload, type Frame, type ToolCall, type ToolReply } from "./fixtures/omp-workload-provider";

const repo = fileURLToPath(new URL("../../", import.meta.url));
const provider = fileURLToPath(new URL("./fixtures/omp-workload-provider.ts", import.meta.url));
const defaultShaper = fileURLToPath(new URL("./spotlight-ext.ts", import.meta.url));
const modes = ["native", "fixed", "lexical"] as const;
const encoding = "O200kBase";
const cutoff = /(?:^|\r?\n)\[cut: ([^\r\n]+)\]\s*$/;

const args = process.argv.slice(2);
assert.ok(args.length === 0 || (args.length === 2 && args[0] === "--shaper"),
	"Usage: bun spotlight/extension/workload.ts [--shaper path/to/spotlight-ext.ts]");
const shaper = args[1] ? resolve(args[1]) : defaultShaper;
const root = realpathSync(mkdtempSync(join(tmpdir(), "spotlight-workload-")));
const workspace = join(root, "workspace");
const home = join(root, "home");
const agentDir = join(home, ".omp", "agent");
const spills = join(home, "spills");
// Deliberately keep user credentials, proxies, model configuration and extensions out of the child process.
const env = {
	PATH: process.env.PATH, PATHEXT: process.env.PATHEXT, SystemRoot: process.env.SystemRoot,
	WINDIR: process.env.WINDIR, ComSpec: process.env.ComSpec,
	HOME: home, USERPROFILE: home, APPDATA: home, LOCALAPPDATA: home,
	XDG_CONFIG_HOME: home, XDG_DATA_HOME: home, XDG_CACHE_HOME: home, XDG_STATE_HOME: home,
	TMPDIR: root, TEMP: root, TMP: root, PI_CODING_AGENT_DIR: agentDir,
	OTEL_SDK_DISABLED: "true", NO_COLOR: "1", PI_INTENT_TRACING: "1", OMP_DAEMON_IDLE_GRACE_MS: "50",
};

function run(command: string, argv: string[], cwd: string): string {
	const result = spawnSync(command, argv, {
		cwd, env, encoding: "utf8", timeout: 8_000, maxBuffer: 4 * 1024 * 1024,
		stdio: ["ignore", "pipe", "pipe"],
	});
	if (result.error) throw result.error;
	assert.equal(result.status, 0, `${command} exited unsuccessfully: ${result.stderr.trim().slice(0, 500)}`);
	return result.stdout;
}

type Replay = {
	mode: typeof modes[number]; frames: Frame[]; replies: Map<string, ToolReply>; calls: Map<string, ToolCall>; wallMs: number;
};

function replay(mode: Replay["mode"]): Replay {
	const trace = join(root, `${mode}.jsonl`);
	const started = performance.now();
	const result = spawnSync("omp", [
		"--mode", "json", "--no-session", "--offline", "--no-prewalk", "--no-title", "--no-lsp",
		"--no-extensions", "--no-skills", "--no-rules", "--no-context-files", "--tools", tools.join(","),
		"--approval-mode", "always-ask", "--model", "spotlight-workload/scripted", "--extension", provider,
		...(mode === "native" ? [] : ["--extension", shaper]), prompt,
	], {
		cwd: workspace, encoding: "utf8", timeout: 8_000, maxBuffer: 4 * 1024 * 1024,
		stdio: ["ignore", "pipe", "pipe"], env: {
			...env, SPOTLIGHT_WORKLOAD_SPILLS: spills, SPOTLIGHT_WORKLOAD_TRACE: trace,
			...(mode === "native" ? {} : {
				SPOTLIGHT_EXT: "1", SPOTLIGHT_EXT_CONFIG: JSON.stringify({ spillDir: spills, tools, lexical: mode === "lexical" }),
			}),
		},
	});
	const wallMs = Math.round(performance.now() - started);
	if (result.error) throw result.error;
	assert.equal(result.status, 0, `${mode} OMP run failed: ${result.stderr.trim().slice(0, 500)}`);
	const frames = readFileSync(trace, "utf8").trimEnd().split("\n").map(line => JSON.parse(line) as Frame);
	assert.ok(frames.length > 1 && !frames.at(-1)?.call, `${mode} did not finish the scripted turn`);
	const replies = new Map<string, ToolReply>();
	const calls = new Map(frames.flatMap(frame => frame.call ? [[frame.call.id, frame.call] as const] : []));
	for (const { recent } of frames) if (recent) replies.set(recent.id, recent);
	assert.deepEqual([...replies.keys()], [...calls.keys()], `${mode} did not return every scheduled tool result`);
	const probe = replies.get("workload_probe");
	if (mode === "native") assert.ok(!probe, "Native baseline unexpectedly ran a recovery probe");
	else {
		const path = calls.get("workload_probe")?.arguments.path;
		assert.ok(path && probe?.tool === "read" && !probe.isError, `${mode} did not complete the native recovery probe`);
		assert.equal([...replies.keys()][0], probe.id);
		assert.ok(typeof path === "string" && path.endsWith(":1-1:raw"), "Recovery probe was not a single-line raw read");
		assert.equal(probe.text, basename(path.slice(0, -":1-1:raw".length), ".txt"));
	}
	return { mode, frames, replies, calls, wallMs };
}

const tokenCache = new Map<string, number>([["", 0]]);
function tokens(text: string): number {
	const cached = tokenCache.get(text);
	if (cached !== undefined) return cached;
	const input = join(root, "token-input.txt");
	writeFileSync(input, text, { mode: 0o600 });
	const stats = JSON.parse(run("omp", ["toks", input, "--json"], workspace)) as {
		source: { kind: string }; encodings: { encoding: string; tokens: number }[];
	};
	assert.equal(stats.source.kind, "file", "omp toks did not tokenize the supplied file");
	const count = stats.encodings.find(row => row.encoding === encoding)?.tokens;
	assert.ok(typeof count === "number" && Number.isSafeInteger(count) && count >= 0, `omp toks did not return ${encoding}`);
	tokenCache.set(text, count);
	return count;
}

const sum = (values: number[]) => values.reduce((total, value) => total + value, 0);
function report(run: Replay, baseline: Replay) {
	const byReply = new Map([...run.replies.values()].map(reply => [reply.id, tokens(reply.text)]));
	const steps = workload.map(step => {
		const initial = run.replies.get(step.id);
		const original = baseline.replies.get(step.id);
		assert.ok(original?.tool === step.name && !original.isError, `Native ${step.name} failed`);
		const missing = step.evidence.filter(needle => !original.text.includes(needle));
		assert.deepEqual(missing, [], `Native ${step.name} did not expose the labeled evidence; check OMP/corpus compatibility`);
		assert.ok(initial?.tool === step.name && !initial.isError, `${run.mode} ${step.name} failed`);
		const spill = cutoff.exec(initial.text)?.[1];
		if (!spill) assert.equal(initial.text === original.text, true, `${run.mode} ${step.name} changed without a spill`);
		else {
			assert.notEqual(run.mode, "native", "Native baseline unexpectedly emitted a cut footer");
			checkSpill(spills, spill);
			assert.equal(readFileSync(spill, "utf8") === original.text, true, `${run.mode} ${step.name} spill differs from native text`);
		}
		const recovery = [...run.replies.values()].filter(reply => reply.id.startsWith(`${step.id}_recover_`));
		const lines = original.text.match(/[^\n]*\n|[^\n]+$/g) ?? [];
		const verifiedRecoveries = recovery.filter(reply => {
			const path = run.calls.get(reply.id)?.arguments.path;
			const range = typeof path === "string" && /:(\d+)-(\d+):raw$/.exec(path);
			return range && spill && path === `${spill}${range[0]}` && reply.tool === "read" && !reply.isError &&
				reply.text === lines.slice(Number(range[1]) - 1, Number(range[2])).join("");
		});
		const visible = step.evidence.filter(needle => initial.text.includes(needle)).length;
		const recovered = step.evidence.filter(needle => !initial.text.includes(needle) && verifiedRecoveries.some(reply => reply.text.includes(needle))).length;
		const ms = run.frames[run.frames.findIndex(frame => frame.call?.id === step.id) + 1]?.callMs;
		return {
			tool: step.name, cut: Boolean(spill), expected: step.evidence.length, visible, recovered,
			initialTokens: byReply.get(step.id)!, recoveryTokens: sum(recovery.map(reply => byReply.get(reply.id)!)),
			recoveryCalls: recovery.length, verifiedRecoveryCalls: verifiedRecoveries.length,
			initialMs: ms === undefined ? null : Math.round(ms * 100) / 100,
		};
	});
	if (run.mode !== "native") assert.ok(steps.some(step => step.cut), `${run.mode} produced no cuts; check that the shaper supports glob and lexical settings`);
	const probeTokens = byReply.get("workload_probe") ?? 0;
	const toolTokens = sum([...byReply.values()]);
	const promptOverheadTokens = tokens(run.frames[0].guidance);
	const extraToolCallTokens = tokens([...run.calls].filter(([id]) => !workload.some(step => step.id === id))
		.map(([, call]) => JSON.stringify({ name: call.name, arguments: call.arguments })).join("\n"));
	const expected = sum(steps.map(step => step.expected));
	const visible = sum(steps.map(step => step.visible));
	const recovered = sum(steps.map(step => step.recovered));
	return {
		mode: run.mode, steps, wallMs: run.wallMs,
		evidence: { visible, recovered, expected, initialRecall: visible / expected,
			finalRecall: (visible + recovered) / expected, complete: visible + recovered === expected },
		tokens: { toolTokens, probeTokens, promptOverheadTokens, extraToolCallTokens,
			toolAndOverheadTokens: toolTokens + promptOverheadTokens + extraToolCallTokens,
			cumulativeToolTokens: sum(run.frames.map(frame => sum(frame.toolIds.map(id => byReply.get(id)!)))),
			cumulativePromptOverheadTokens: sum(run.frames.map(frame => tokens(frame.guidance))),
		},
	};
}

try {
	mkdirSync(agentDir, { recursive: true, mode: 0o700 });
	mkdirSync(spills, { mode: 0o700 });
	writeFileSync(join(agentDir, "config.yml"), [
		"spotlight: { experiment: { enabled: false } }", "telemetry: { otlpExportEnabled: false }",
		"startup: { checkUpdate: false }", "update: { auto: false }", 'marketplace: { autoUpdate: "off" }',
		"mcp: { shared: false }", "tools: { outputMaxColumns: 0 }", 'bash: { direnv: "off" }',
	].join("\n"));
	const revision = run("git", ["rev-parse", "--verify", "HEAD"], repo).trim();
	// Copy only named, committed Spotlight text, never worktree captures, models or settings.
	for (const file of corpus) {
		const target = join(workspace, file);
		mkdirSync(dirname(target), { recursive: true });
		writeFileSync(target, run("git", ["show", `${revision}:spotlight/${file}`], repo));
	}
	const omp = run("omp", ["--version"], workspace).trim();
	const runs = modes.map(replay);
	const results = runs.map(result => report(result, runs[0]));
	console.log(JSON.stringify({
		omp, revision, corpus, encoding,
		limitations: [
			"One scripted task with known evidence labels; deterministic spill scanning is not LLM task quality or natural reread behavior.",
			"Token counts are offline estimates from exact text, not provider usage; omit provider message framing, shared prompt/user content, caching and answer generation.",
			"Tool counts include markers, probe and recovery replies. Extra system guidance and newline-joined probe/recovery call JSON are counted separately. Cumulative counts weight the tool text and guidance by actual model calls.",
			"One sample per mode, fixed execution order; wall time includes OMP startup and scripting. Tool times are start-to-end, not isolated shaper latency. Small results may not be cut; random spill IDs and absolute paths can change token counts slightly.",
		],
		results: results.map(result => ({ ...result,
			savedToolAndOverheadTokens: results[0].tokens.toolAndOverheadTokens - result.tokens.toolAndOverheadTokens,
		})),
	}, null, 2));
} finally {
	for (let attempt = 0;; attempt++) {
		try { await rm(root, { recursive: true, force: true }); break; }
		catch (error) {
			// The short-lived Windows daemon may still be releasing handles in the isolated profile.
			if (attempt === 3 || (error as NodeJS.ErrnoException).code !== "EPERM") throw error;
			await delay(100);
		}
	}
}
