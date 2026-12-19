// Run: bun spotlight/extension/workload.ts --help
import assert from "node:assert/strict";
import { execFile, spawnSync } from "node:child_process";
import { mkdirSync, mkdtempSync, readFileSync, realpathSync, writeFileSync } from "node:fs";
import { rm } from "node:fs/promises";
import { tmpdir } from "node:os";
import { basename, dirname, join, resolve } from "node:path";
import { setTimeout as delay } from "node:timers/promises";
import { parseArgs, promisify } from "node:util";
import { fileURLToPath } from "node:url";
import { checkSpill, cutoff, isRecovery, probeId, tasks, tools, type Frame, type Task, type ToolCall, type ToolReply } from "./fixtures/omp-workload-provider";

const repo = fileURLToPath(new URL("../../", import.meta.url));
const provider = fileURLToPath(new URL("./fixtures/omp-workload-provider.ts", import.meta.url));
const defaultShaper = fileURLToPath(new URL("./spotlight-ext.ts", import.meta.url));
const modes = ["native", "fixed", "lexical"] as const;
const encoding = "O200kBase";
const childTimeoutMs = 8_000;
const maxBuffer = 4 * 1024 * 1024;
const rawFromFirst = ":1-1:raw";
const execFileAsync = promisify(execFile);
const usage = `Usage: bun spotlight/extension/workload.ts [--task all|${tasks.map(task => task.id).join("|")}] [--shaper FILE] [--revision COMMIT] [--repeat 1|2|3]`;
const { values: cli } = parseArgs({ args: process.argv.slice(2), options: {
	task: { type: "string", default: "all" }, shaper: { type: "string" },
	revision: { type: "string", default: "HEAD" }, repeat: { type: "string", default: "1" }, help: { type: "boolean" },
} });
if (cli.help) {
	console.log(`${usage}\nRuns an offline native/fixed/lexical comparison; --task legacy selects the original five calls.`);
	process.exit(0);
}
const selection = cli.task === "all" ? tasks : tasks.filter(task => task.id === cli.task);
assert.ok(selection.length && /^[123]$/.test(cli.repeat), usage);
const repeats = Number(cli.repeat);
const shaper = cli.shaper ? resolve(cli.shaper) : defaultShaper;
const root = realpathSync(mkdtempSync(join(tmpdir(), "spotlight-workload-")));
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

function run(command: string, argv: string[], cwd: string, childEnv: NodeJS.ProcessEnv = env): string {
	const result = spawnSync(command, argv, {
		cwd, env: childEnv, encoding: "utf8", timeout: childTimeoutMs, maxBuffer,
		stdio: ["ignore", "pipe", "pipe"],
	});
	if (result.error) throw result.error;
	assert.equal(result.status, 0, `${command} exited unsuccessfully: ${result.stderr.trim().slice(0, 500)}`);
	return result.stdout;
}

type Mode = typeof modes[number];
type Replay = {
	mode: Mode; frames: Frame[]; replies: Map<string, ToolReply>; calls: Map<string, ToolCall>;
	callMs: Map<string, number>; wallMs: number;
};

function replay(task: Task, mode: Mode, round: number, workspace: string): Replay {
	const label = `${task.id}/${mode}/${round + 1}`;
	const trace = join(root, `${task.id}-${mode}-${round}.jsonl`);
	const started = performance.now();
	run("omp", [
		"--mode", "json", "--no-session", "--offline", "--no-prewalk", "--no-title", "--no-lsp",
		"--no-extensions", "--no-skills", "--no-rules", "--no-context-files", "--tools", tools.join(","),
		"--approval-mode", "always-ask", "--model", "spotlight-workload/scripted", "--extension", provider,
		...(mode === "native" ? [] : ["--extension", shaper]), task.prompt,
	], workspace, {
		...env, SPOTLIGHT_WORKLOAD_SPILLS: spills, SPOTLIGHT_WORKLOAD_TRACE: trace, SPOTLIGHT_WORKLOAD_TASK: task.id,
		...(mode === "native" ? {} : {
			SPOTLIGHT_EXT: "1", SPOTLIGHT_EXT_CONFIG: JSON.stringify({ spillDir: spills, tools, lexical: mode === "lexical" }),
		}),
	});
	const wallMs = performance.now() - started;
	const frames = readFileSync(trace, "utf8").trimEnd().split("\n").map(line => JSON.parse(line) as Frame);
	assert.ok(frames.length > 1 && frames.slice(0, -1).every(frame => frame.call) && !frames.at(-1)?.call,
		`${label}: did not finish the scripted turn`);
	const replies = new Map<string, ToolReply>();
	const calls = new Map<string, ToolCall>();
	const callMs = new Map<string, number>();
	for (let i = 0; i < frames.length; i++) {
		const prior = frames[i - 1]?.call;
		const { call, callMs: ms, changes } = frames[i];
		if (prior) {
			assert.ok(changes.some(reply => reply.id === prior.id), `${label}: missing model-visible result for ${prior.id}`);
			assert.ok(typeof ms === "number" && Number.isFinite(ms) && ms >= 0, `${label}: missing latency for ${prior.id}`);
			callMs.set(prior.id, ms);
		}
		for (const reply of changes) if (!replies.has(reply.id)) replies.set(reply.id, reply);
		if (call) {
			assert.ok(!calls.has(call.id), `${label}: duplicate ${call.id}`);
			calls.set(call.id, call);
		}
	}
	assert.deepEqual([...replies.keys()], [...calls.keys()], `${label}: not every scheduled call returned`);
	const probe = replies.get(probeId);
	if (mode === "native") assert.ok(!probe && frames.every(frame => !frame.guidance), `${label}: native run received Spotlight guidance`);
	else {
		const path = calls.get(probeId)?.arguments.path;
		assert.ok(path && path.endsWith(rawFromFirst) && probe?.tool === "read" && !probe.isError, `${label}: did not complete the native recovery probe`);
		assert.equal(calls.keys().next().value, probeId, `${label}: probe was not the first call`);
		const file = path.slice(0, -rawFromFirst.length);
		checkSpill(spills, file);
		const marker = readFileSync(file, "utf8");
		const name = basename(file, ".txt");
		assert.ok(name.length === 22 ? /^[a-f\d]{12}$/.test(marker) : marker === name, `${label}: invalid probe fixture marker`);
		assert.equal(probe.text === marker, true, `${label}: probe reply differed from the fixture file`);
		assert.ok(frames[0].guidance.startsWith("Local Spotlight:") && frames[0].guidance.split(/\r?\n/).includes(`Spotlight recovery check: read ${path}`),
			`${label}: activation guidance was not captured`);
	}
	return { mode, frames, replies, calls, callMs, wallMs };
}

const tokenCache = new Map<string, number>([["", 0]]);
const tokens = (text: string) => {
	const result = tokenCache.get(text);
	assert.ok(result !== undefined, "Missing token sample");
	return result;
};

async function tokenize(texts: Set<string>): Promise<void> {
	const files = join(root, "token-inputs");
	mkdirSync(files, { mode: 0o700 });
	// omp 19.8.2 joins positional operands as literal text, rather than taking a file batch.
	// Deduplicate exact inputs across all modes/rounds and feed one file per child with bounded parallelism.
	const inputs = [...texts].filter(text => !tokenCache.has(text)).entries();
	const workers = Array.from({ length: 4 }, async () => {
		for (const [index, text] of inputs) {
			const input = join(files, `${index}.txt`);
			writeFileSync(input, text, { mode: 0o600 });
			const { stdout } = await execFileAsync("omp", ["toks", input, "--json"], { cwd: root, env, timeout: childTimeoutMs, maxBuffer, encoding: "utf8" });
			const stats = JSON.parse(stdout) as { source: { kind: string }; encodings: { encoding: string; tokens: number }[] };
			assert.equal(stats.source.kind, "file", "omp toks did not tokenize the supplied file");
			const count = stats.encodings.find(row => row.encoding === encoding)?.tokens;
			assert.ok(typeof count === "number" && Number.isSafeInteger(count) && count >= 0, `omp toks did not return ${encoding}`);
			tokenCache.set(text, count);
		}
	});
	for (const worker of await Promise.allSettled(workers)) if (worker.status === "rejected") throw worker.reason;
}

const sum = (values: Iterable<number>) => { let total = 0; for (const value of values) total += value; return total; };
const ms = (value: number) => Math.round(value * 100) / 100;
function latency(samples: number[]) {
	if (!samples.length) return { n: 0, min: null, p50: null, p95: null, max: null };
	const sorted = samples.sort((a, b) => a - b);
	const at = (q: number) => ms(sorted[Math.ceil(q * sorted.length) - 1]);
	return { n: samples.length, min: ms(sorted[0]), p50: at(0.5), p95: at(0.95), max: at(1) };
}

interface TokenInputs {
	extraJson: string; probeJson: string; recoveryJson: string;
	frames: { guidance: string; tool: string[]; extraJson: string[]; primaryJson: string[] }[];
}

function account(task: Task, replay: Replay): TokenInputs {
	const primary = new Set(task.steps.map(step => step.id));
	const json = new Map([...replay.calls].map(([id, { name, arguments: args }]) => [id, JSON.stringify({ name, arguments: args })]));
	const extraCalls = [...json].filter(([id]) => !primary.has(id));
	const extraJson = extraCalls.map(([, text]) => text).join("\n");
	const probeJson = json.get(probeId) ?? "";
	const recoveryJson = extraCalls.filter(([id]) => id !== probeId).map(([, text]) => text).join("\n");
	const shown = new Map<string, string>();
	const frames = replay.frames.map(frame => {
		for (const reply of frame.changes) shown.set(reply.id, reply.text);
		return {
			guidance: frame.guidance, tool: frame.toolIds.map(id => {
				const text = shown.get(id);
				assert.ok(text !== undefined, `Missing model-visible text for ${id}`);
				return text;
			}),
			extraJson: frame.callIds.filter(id => !primary.has(id)).map(id => json.get(id)!),
			primaryJson: frame.callIds.filter(id => primary.has(id)).map(id => json.get(id)!),
		};
	});
	return { extraJson, probeJson, recoveryJson, frames };
}

interface EvidenceCounts { expected: number; visible: number; reused: number; recovered: number }
interface StepReport extends EvidenceCounts {
	id: string; tool: string; cut: boolean; reusedRows: boolean; missing: string[];
	initialTokens: number; recoveryTokens: number; recoveryCalls: number; verifiedRecoveryCalls: number; initialMs: number;
}
interface TokenTotals {
	toolTokens: number; primaryToolTokens: number; probeTokens: number; recoveryTokens: number;
	promptOverheadTokens: number; extraToolCallTokens: number; probeCallTokens: number; recoveryCallTokens: number; toolAndOverheadTokens: number;
	cumulativeToolTokens: number; cumulativePromptOverheadTokens: number; cumulativeExtraToolCallTokens: number;
	cumulativePrimaryToolCallTokens: number; cumulativeToolAndOverheadTokens: number; cumulativeIncludingPrimaryCalls: number;
}
interface Report {
	mode: Mode; steps: StepReport[]; wallMs: number; modelFrames: number; tokens: TokenTotals;
	evidence: EvidenceCounts & { initialRecall: number; finalRecall: number; complete: boolean };
}

function report(task: Task, replay: Replay, baseline: Replay, input: TokenInputs): Report {
	const label = `${task.id}/${replay.mode}`;
	const recoveredByStep = new Map<string, readonly ToolReply[]>();
	const byReply = new Map([...replay.replies.values()].map(reply => [reply.id, tokens(reply.text)]));
	const steps = task.steps.map(step => {
		const initial = replay.replies.get(step.id);
		const original = baseline.replies.get(step.id);
		assert.ok(original?.tool === step.name && !original.isError, `${label}: native ${step.id} failed`);
		assert.deepEqual(step.evidence.filter(needle => !original.text.includes(needle)), [], `${label}: native ${step.id} did not expose the labeled evidence; check revision/OMP`);
		assert.ok(initial?.tool === step.name && !initial.isError, `${label}: ${step.id} failed`);
		if (step.repeatOf) assert.equal(original.text === baseline.replies.get(step.repeatOf)?.text, true, `${label}: native repeated search changed`);
		const spill = cutoff.exec(initial.text)?.[1];
		if (step.expect === "unchanged") assert.ok(!spill, `${label}: ${step.id} should pass through unchanged`);
		if (replay.mode !== "native" && step.expect === "cut") assert.ok(spill, `${label}: ${step.id} did not produce a Spotlight cut`);
		if (!spill) assert.equal(initial.text === original.text, true, `${label}: ${step.id} changed without a spill`);
		else {
			assert.notEqual(replay.mode, "native", `${label}: native baseline unexpectedly emitted a cut footer`);
			checkSpill(spills, spill);
			assert.equal(readFileSync(spill, "utf8") === original.text, true, `${label}: ${step.id} spill differs from native text`);
		}
		const recovery = [...replay.replies.values()].filter(reply => isRecovery(step, reply.id));
		const lines = recovery.length ? original.text.match(/[^\n]*\n|[^\n]+$/g) ?? [] : [];
		for (const reply of recovery) {
			const path = replay.calls.get(reply.id)?.arguments.path;
			const range = path && /:(\d+)-(\d+):raw$/.exec(path);
			assert.ok(range && spill && path === `${spill}${range[0]}` && reply.tool === "read" && !reply.isError,
				`${label}: ${reply.id} was not a successful native raw read of the advertised spill`);
			const first = Number(range[1]);
			const last = Number(range[2]);
			assert.ok(first >= 1 && last >= first && last <= lines.length && last - first < 12, `${label}: ${reply.id} requested an invalid range`);
			assert.equal(reply.text === lines.slice(first - 1, last).join(""), true, `${label}: ${reply.id} differs from native text`);
		}
		if (spill && step.exerciseRecovery) assert.ok(recovery.length, `${label}: ${step.id} did not exercise native recovery`);
		const frameIndex = replay.frames.findIndex(frame => frame.changes.some(reply => reply.id === step.id));
		const carried = step.repeatOf ? [step.repeatOf, ...recoveredByStep.get(step.repeatOf)!.map(reply => reply.id)].flatMap(id => {
			const position = replay.frames[frameIndex].toolIds.indexOf(id);
			return position < 0 ? [] : [input.frames[frameIndex].tool[position]];
		}) : [];
		recoveredByStep.set(step.id, recovery);
		const visible = step.evidence.filter(needle => initial.text.includes(needle));
		const reused = step.evidence.filter(needle => !visible.includes(needle) && carried.some(text => text.includes(needle)));
		const recovered = step.evidence.filter(needle => !visible.includes(needle) && !reused.includes(needle) && recovery.some(reply => reply.text.includes(needle)));
		return {
			id: step.id, tool: step.name, cut: Boolean(spill), reusedRows: /^↺ :\d+-\d+\r?$/m.test(initial.text),
			expected: step.evidence.length, visible: visible.length, reused: reused.length, recovered: recovered.length,
			missing: step.evidence.filter(needle => !visible.includes(needle) && !reused.includes(needle) && !recovered.includes(needle)),
			initialTokens: byReply.get(step.id)!, recoveryTokens: sum(recovery.map(reply => byReply.get(reply.id)!)),
			recoveryCalls: recovery.length, verifiedRecoveryCalls: recovery.length, initialMs: ms(replay.callMs.get(step.id)!),
		};
	});
	if (replay.mode !== "native" && task.steps.some(step => step.expect !== "unchanged")) {
		assert.ok(steps.some(step => step.cut), `${label}: produced no cuts`);
	}
	const toolTokens = sum(byReply.values());
	const primaryToolTokens = sum(steps.map(step => step.initialTokens));
	const recoveryTokens = sum(steps.map(step => step.recoveryTokens));
	const probeTokens = byReply.get(probeId) ?? 0;
	assert.equal(toolTokens, primaryToolTokens + recoveryTokens + probeTokens, `${label}: unaccounted tool output`);
	const promptOverheadTokens = tokens(replay.frames[0].guidance);
	const extraToolCallTokens = tokens(input.extraJson);
	const cumulativeToolTokens = sum(input.frames.map(frame => sum(frame.tool.map(tokens))));
	const cumulativePromptOverheadTokens = sum(input.frames.map(frame => tokens(frame.guidance)));
	const cumulativeExtraToolCallTokens = sum(input.frames.map(frame => sum(frame.extraJson.map(tokens))));
	const cumulativePrimaryToolCallTokens = sum(input.frames.map(frame => sum(frame.primaryJson.map(tokens))));
	const cumulativeToolAndOverheadTokens = cumulativeToolTokens + cumulativePromptOverheadTokens + cumulativeExtraToolCallTokens;
	return {
		mode: replay.mode, steps, wallMs: ms(replay.wallMs), modelFrames: input.frames.length,
		evidence: evidence(steps),
		tokens: { toolTokens, primaryToolTokens, probeTokens, recoveryTokens, promptOverheadTokens, extraToolCallTokens,
			probeCallTokens: tokens(input.probeJson), recoveryCallTokens: tokens(input.recoveryJson),
			toolAndOverheadTokens: toolTokens + promptOverheadTokens + extraToolCallTokens,
			cumulativeToolTokens, cumulativePromptOverheadTokens, cumulativeExtraToolCallTokens, cumulativePrimaryToolCallTokens,
			cumulativeToolAndOverheadTokens, cumulativeIncludingPrimaryCalls: cumulativeToolAndOverheadTokens + cumulativePrimaryToolCallTokens,
		},
	};
}

function evidence(rows: readonly EvidenceCounts[]): Report["evidence"] {
	const expected = sum(rows.map(row => row.expected));
	const visible = sum(rows.map(row => row.visible));
	const reused = sum(rows.map(row => row.reused));
	const recovered = sum(rows.map(row => row.recovered));
	const final = visible + reused + recovered;
	return { visible, reused, recovered, expected, initialRecall: visible / expected, finalRecall: final / expected, complete: final === expected };
}

function savings(totals: TokenTotals, native: TokenTotals) {
	return {
		savedToolAndOverheadTokens: native.toolAndOverheadTokens - totals.toolAndOverheadTokens,
		savedCumulativeToolAndOverheadTokens: native.cumulativeToolAndOverheadTokens - totals.cumulativeToolAndOverheadTokens,
		savedCumulativeIncludingPrimaryCalls: native.cumulativeIncludingPrimaryCalls - totals.cumulativeIncludingPrimaryCalls,
	};
}

function summarize(rows: readonly { stats: Report; replay: Replay }[]) {
	assert.ok(rows.length);
	const reports = rows.map(row => row.stats);
	const steps = reports.flatMap(report => report.steps);
	const latencies = { primary: [] as number[], probe: [] as number[], recovery: [] as number[] };
	for (const { stats, replay } of rows) {
		const primary = new Set(stats.steps.map(step => step.id));
		for (const [id, value] of replay.callMs) latencies[id === probeId ? "probe" : primary.has(id) ? "primary" : "recovery"].push(value);
	}
	const tokens = { ...reports[0].tokens };
	for (const key of Object.keys(tokens) as Array<keyof typeof tokens>) tokens[key] = sum(reports.map(report => report.tokens[key]));
	return {
		mode: reports[0].mode, runs: rows.length, evidence: evidence(steps), tokens,
		calls: { primary: steps.length, cuts: steps.filter(step => step.cut).length, repeatedCuts: steps.filter(step => step.reusedRows).length,
			probes: latencies.probe.length, recovery: latencies.recovery.length, verifiedRecovery: sum(steps.map(step => step.verifiedRecoveryCalls)),
			modelFrames: sum(reports.map(report => report.modelFrames)),
		},
		latencyMs: { wall: latency(rows.map(row => row.replay.wallMs)), tool: latency(Object.values(latencies).flat()),
			primary: latency(latencies.primary), probe: latency(latencies.probe), recovery: latency(latencies.recovery),
		},
	};
}

function compare(rows: readonly { stats: Report; replay: Replay }[]) {
	const summaries = modes.map(mode => summarize(rows.filter(row => row.stats.mode === mode)));
	return summaries.map(summary => ({ ...summary, ...savings(summary.tokens, summaries[0].tokens) }));
}

try {
	mkdirSync(agentDir, { recursive: true, mode: 0o700 });
	mkdirSync(spills, { mode: 0o700 });
	writeFileSync(join(agentDir, "config.yml"), [
		"spotlight: { experiment: { enabled: false } }", "telemetry: { otlpExportEnabled: false }",
		"startup: { checkUpdate: false }", "update: { auto: false }", 'marketplace: { autoUpdate: "off" }',
		"mcp: { shared: false }", "tools: { outputMaxColumns: 0 }", 'bash: { direnv: "off" }',
	].join("\n"));
	const revision = run("git", ["rev-parse", "--verify", "--end-of-options", `${cli.revision}^{commit}`], repo).trim();
	assert.match(revision, /^[a-f\d]{40,64}$/);
	const omp = run("omp", ["--version"], root).trim();
	const blobs = new Map<string, string>();
	const samples = selection.map(task => {
		const workspace = join(root, task.id);
		// Copy only named, committed repo text, never worktree captures, models or settings.
		for (const file of task.corpus) {
			let source = blobs.get(file);
			if (source === undefined) {
				source = run("git", ["show", `${revision}:spotlight/${file}`], repo);
				blobs.set(file, source);
			}
			const target = join(workspace, file);
			mkdirSync(dirname(target), { recursive: true });
			writeFileSync(target, source);
		}
		const rounds = Array.from({ length: repeats }, (_, round) => {
			const rotated = [...modes.slice(round), ...modes.slice(0, round)];
			const runs = new Map(rotated.map(mode => [mode, replay(task, mode, round, workspace)]));
			return modes.map(mode => {
				const run = runs.get(mode)!;
				return { run, inputs: account(task, run) };
			});
		});
		return { task, rounds };
	});
	const texts = new Set<string>();
	for (const sample of samples) for (const round of sample.rounds) for (const { run, inputs } of round) {
		for (const reply of run.replies.values()) texts.add(reply.text);
		for (const text of [inputs.extraJson, inputs.probeJson, inputs.recoveryJson]) texts.add(text);
		for (const frame of inputs.frames) for (const text of [frame.guidance, ...frame.extraJson, ...frame.primaryJson, ...frame.tool]) texts.add(text);
	}
	const tokenizerStarted = performance.now();
	await tokenize(texts);
	const tokenizer = { inputs: tokenCache.size - 1, wallMs: ms(performance.now() - tokenizerStarted) };
	const byTask = samples.map(({ task, rounds }) => ({ task, rounds: rounds.map(round => round.map(({ run, inputs }) => ({
		replay: run, stats: report(task, run, round[0].run, inputs),
	}))) }));
	const result = {
		omp, revision, encoding, tokenizer, repeats,
		limitations: [
			"Scripts use known evidence labels, not a live model. Repeated searches are deliberately scheduled, not inferred user behavior. Spill scanning reads at most eight 12-row bands per step; the spill-safety task exercises one advertised band even if no label is missing.",
			"Pinned-by-revision committed Spotlight code/docs only; not a held-out repository benchmark. Native OMP settings are shared. Fixed and lexical use the same allowlist and default budgets; stay conservative about generalization.",
			"Estimated o200k tokens from exact tool text, Spotlight system guidance and compact call JSON (name and args, no IDs). Net extra call JSON is newline-joined for legacy comparability; cumulative counts encode each visible call separately. Excludes other prompts, provider serialization, caching, thinking and answers. Probe/recovery call JSON subtotals may not sum to the joined total.",
			"Net counts include tool text, one activation guidance and extra probe/recovery call JSON. Cumulative counts sum visible tool/guidance text and the estimated JSON for call IDs still present on each scripted model frame. A separate cumulative total includes primary call JSON. Positive savings favor shaping.",
			"Wall time includes process startup and offline scripting, excludes tokenization; tool time spans native OMP start/end hooks, not isolated shaping. Distributions use nearest-rank percentiles, not a tail-latency benchmark. Optional repeats rotate mode order. Random spill paths and probe contents can vary token counts slightly.",
		],
		tasks: byTask.map(({ task, rounds }) => ({ id: task.id, prompt: task.prompt, corpus: task.corpus, summary: compare(rounds.flat()),
			rounds: rounds.map((rows, index) => ({ round: index + 1, results: rows.map(({ stats }) => ({ ...stats, ...savings(stats.tokens, rows[0].stats.tokens) })) })),
		})),
		aggregate: compare(byTask.flatMap(({ rounds }) => rounds.flat())),
	};
	console.log(JSON.stringify(result, null, 2));
	if (result.aggregate.some(mode => !mode.evidence.complete)) process.exitCode = 1;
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
