import assert from "node:assert/strict";
import { spawnSync, type SpawnSyncReturns } from "node:child_process";
import { copyFileSync, existsSync, mkdirSync, mkdtempSync, readFileSync, realpathSync, writeFileSync } from "node:fs";
import { rm } from "node:fs/promises";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { test } from "node:test";
import { fileURLToPath } from "node:url";
import { inputFile, inputIntent, readId } from "./fixtures/omp-recorder-provider";

const prompt = "Inspect the synthetic azurite semaphore record.";
const textMarker = "synthetic alabaster paragraph";
const body = Array.from({ length: 24 }, (_, index) => `${textMarker} ${index + 1}: the numbered marker is present.`).join("\n");
const provider = fileURLToPath(new URL("./fixtures/omp-recorder-provider.ts", import.meta.url));

type Event = {
	type: string;
	toolName?: string;
	toolCallId?: string;
	message?: {
		role: string;
		toolCallId?: string;
		isError?: boolean;
		content: { type: string; text?: string }[];
	};
};

test("a locally installed recorder is opt-in, private and passive in a native OMP turn", { timeout: 30_000 }, t => {
	const root = realpathSync(mkdtempSync(join(tmpdir(), "spotlight-recorder-install-")));
	t.after(() => rm(root, { recursive: true, force: true, maxRetries: 5, retryDelay: 100 }));
	const cwd = join(root, "workspace");
	const home = join(root, "home");
	const agentDir = join(home, ".omp", "agent");
	const packageDir = join(root, "package");
	for (const dir of [cwd, agentDir, packageDir]) mkdirSync(dir, { recursive: true, mode: 0o700 });
	for (const file of ["package.json", "spotlight-train.ts", "spotlight-collector.ts", "README.md"]) {
		copyFileSync(fileURLToPath(new URL(file, import.meta.url)), join(packageDir, file));
	}
	writeFileSync(join(cwd, inputFile), `${body}\n`);
	writeFileSync(join(agentDir, "config.yml"), [
		"spotlight: { experiment: { enabled: false } }",
		"telemetry: { otlpExportEnabled: false }",
		"startup: { checkUpdate: false }",
		"update: { auto: false }",
		'marketplace: { autoUpdate: "off" }',
		"mcp: { shared: false }",
	].join("\n"));

	// Inherit OS launch necessities, not account credentials, config or feature flags.
	const env: NodeJS.ProcessEnv = {
		PATH: process.env.PATH, PATHEXT: process.env.PATHEXT, SystemRoot: process.env.SystemRoot,
		WINDIR: process.env.WINDIR, ComSpec: process.env.ComSpec,
		HOME: home, USERPROFILE: home, APPDATA: home, LOCALAPPDATA: home,
		XDG_CONFIG_HOME: home, XDG_DATA_HOME: home, XDG_CACHE_HOME: home, XDG_STATE_HOME: home,
		TMPDIR: root, TEMP: root, TMP: root, PI_CODING_AGENT_DIR: agentDir,
		OTEL_SDK_DISABLED: "true", NO_COLOR: "1", PI_INTENT_TRACING: "1",
		OMP_DAEMON_IDLE_GRACE_MS: "50", BUN_INSTALL_CACHE_DIR: join(root, "bun-cache"),
		npm_config_cache: join(root, "npm-cache"), npm_config_offline: "true",
	};
	function run(args: string[], vars = env) {
		return spawnSync("omp", args, {
			cwd, env: vars, encoding: "utf8", timeout: 6_000, maxBuffer: 4 * 1024 * 1024, stdio: ["ignore", "pipe", "pipe"],
		});
	}
	function successful(run: SpawnSyncReturns<string>, step: string): string {
		if (run.error) throw run.error;
		const diagnostics = `${run.stderr}\n${run.stdout}`.replaceAll("\\", "/")
			.replaceAll(root.replaceAll("\\", "/"), "<smoke>").trim();
		assert.equal(run.status, 0, `OMP ${step} failed: ${diagnostics.slice(0, 750)}`);
		return run.stdout;
	}

	const install = run(["install", packageDir]);
	if (install.error && "code" in install.error && install.error.code === "ENOENT") {
		return t.skip("OMP executable not found on PATH");
	}
	successful(install, "local package install");

	function turn(mode: "baseline" | "disabled" | "enabled" | "upstream") {
		const output = join(root, `${mode}.jsonl`);
		const promptDigests = join(root, `${mode}-system-prompts`);
		const stdout = successful(run([
			"--mode", "json", "--no-session", "--offline", "--no-prewalk", "--no-title", "--no-lsp",
			"--no-skills", "--no-rules", "--no-context-files", "--tools", "read", "--approval-mode", "always-ask",
			"--model", "spotlight-recorder-smoke/scripted", "--extension", provider,
			...(mode === "baseline" ? ["--no-extensions"] : []), prompt,
		], {
			...env, SPOTLIGHT_SMOKE_PROMPT_DIGESTS: promptDigests, SPOTLIGHT_TRAIN_OUT: output,
			...(mode === "disabled" ? {} : { SPOTLIGHT_TRAIN: "spotlight" }),
			...(mode === "upstream" ? { PI_SPOTLIGHT_EXPERIMENT: "1" } : {}),
		}), `${mode} turn`);
		const events: Event[] = stdout.trimEnd().split(/\r?\n/).map(line => JSON.parse(line));
		assert.deepEqual(events.filter(event => event.type === "tool_execution_start")
			.map(event => [event.toolName, event.toolCallId]), [["read", readId]], `${mode}: expected exactly one native read`);
		const result = events.find(event => event.type === "message_end" && event.message?.role === "toolResult"
			&& event.message.toolCallId === readId)?.message;
		assert.equal(result?.isError, false, `${mode}: the native read did not succeed`);
		assert.equal(result.content.find(block => block.type === "text")?.text?.trimEnd(), body, `${mode}: the read body changed`);
		return { output, systemPromptDigests: readFileSync(promptDigests, "utf8") };
	}

	const baseline = turn("baseline");
	assert.ok(!existsSync(baseline.output), "Baseline unexpectedly recorded with extension discovery off");
	const disabled = turn("disabled");
	assert.ok(!existsSync(disabled.output), "Installing the recorder must not enable it");
	assert.equal(disabled.systemPromptDigests, baseline.systemPromptDigests, "Disabled recorder changed the model's system prompts");

	const enabled = turn("enabled");
	assert.equal(enabled.systemPromptDigests, baseline.systemPromptDigests, "Enabled recorder changed the model's system prompts");
	assert.ok(existsSync(enabled.output), "OMP discovered no active recorder from the installed package");
	const captured = readFileSync(enabled.output, "utf8");
	const rows: Record<string, unknown>[] = captured.trimEnd().split(/\r?\n/).map(line => JSON.parse(line));
	assert.ok(rows.some(row => row.tool === "read" && row.status === "untraced"), "No untraced native read was recorded");
	const portableCapture = captured.replaceAll("\\\\", "/");
	for (const marker of [textMarker, prompt, inputIntent, inputFile, readId, cwd.replaceAll("\\", "/")]) {
		assert.ok(!portableCapture.includes(marker), "The recorder wrote raw turn data");
	}
	assert.doesNotMatch(captured, /"(?:text|content|observation|intent|prompt|user|source|args|path|cwd)"\s*:/i);

	// Exercise real deterministic upstream Spotlight. Offline, no account or ranking service.
	const upstream = turn("upstream");
	const trace = JSON.parse(readFileSync(upstream.output, "utf8").trim());
	assert.ok(trace.status === "traced" || trace.status === "score-free", "Expected native Spotlight trace, not an inferred ranking");
	assert.equal(trace.tool, "read");
	assert.ok(trace.spotlight.inTokens > 0 && trace.spotlight.outTokens > 0);
	assert.equal(trace.observation, undefined);
});
