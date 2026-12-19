import assert from "node:assert/strict";
import { execFile } from "node:child_process";
import { once } from "node:events";
import { copyFileSync, existsSync, mkdirSync, mkdtempSync, readFileSync, realpathSync, writeFileSync } from "node:fs";
import { rm } from "node:fs/promises";
import { createConnection, createServer, type Socket } from "node:net";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { test } from "node:test";
import { fileURLToPath } from "node:url";
import { promisify } from "node:util";
import { inputFile, inputIntent, readId } from "./fixtures/omp-recorder-provider";
import { startCollector } from "./spotlight-collector";
import { testTLS } from "./fixtures/test-tls";

const exec = promisify(execFile);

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

test("a locally installed recorder is opt-in, private and passive with local or remote capture", { timeout: 45_000 }, async t => {
	const root = realpathSync(mkdtempSync(join(tmpdir(), "spotlight-recorder-install-")));
	let closeCollector: (() => Promise<void>) | undefined;
	let closeRelay: (() => Promise<void>) | undefined;
	t.after(async () => {
		try {
			try { await closeRelay?.(); }
			finally { await closeCollector?.(); }
		} finally {
			await rm(root, { recursive: true, force: true, maxRetries: 5, retryDelay: 100 });
		}
	});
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
	const sink = "http://127.0.0.1:1";
	const env: NodeJS.ProcessEnv = {
		PATH: process.env.PATH, PATHEXT: process.env.PATHEXT, SystemRoot: process.env.SystemRoot,
		WINDIR: process.env.WINDIR, ComSpec: process.env.ComSpec,
		HOME: home, USERPROFILE: home, APPDATA: home, LOCALAPPDATA: home,
		XDG_CONFIG_HOME: home, XDG_DATA_HOME: home, XDG_CACHE_HOME: home, XDG_STATE_HOME: home,
		TMPDIR: root, TEMP: root, TMP: root, PI_CODING_AGENT_DIR: agentDir,
		OTEL_SDK_DISABLED: "true", NO_COLOR: "1", PI_INTENT_TRACING: "1",
		OMP_DAEMON_IDLE_GRACE_MS: "50", BUN_INSTALL_CACHE_DIR: join(root, "bun-cache"),
		npm_config_cache: join(root, "npm-cache"), npm_config_offline: "true",
		HTTP_PROXY: sink, HTTPS_PROXY: sink, ALL_PROXY: sink, NO_PROXY: "127.0.0.1",
		STENCIL_CLOUD_URL: sink, STENCIL_SPOTLIGHT_URL: sink,
	};
	async function run(args: string[], step: string, vars = env): Promise<string> {
		try {
			const run = exec("omp", args, {
				cwd, env: vars, encoding: "utf8", timeout: 6_000, maxBuffer: 4 * 1024 * 1024, windowsHide: true,
			});
			// OMP also reads piped stdin when the prompt was supplied via argv.
			run.child.stdin?.end();
			return (await run).stdout;
		} catch (error) {
			if (!(error instanceof Error) || !("code" in error) || error.code === "ENOENT" ||
				!("stderr" in error) || !("stdout" in error)) throw error;
			const diagnostics = `${error.stderr}\n${error.stdout}`.replaceAll("\\", "/")
				.replaceAll(root.replaceAll("\\", "/"), "<smoke>").trim();
			throw new Error(`OMP ${step} failed: ${diagnostics.slice(0, 750)}`);
		}
	}

	try {
		await run(["install", packageDir], "local package install");
	} catch (error) {
		if (error instanceof Error && "code" in error && error.code === "ENOENT") return t.skip("OMP executable not found on PATH");
		throw error;
	}

	async function turn(mode: string, recorderEnv: NodeJS.ProcessEnv) {
		const promptDigests = join(root, `${mode}-system-prompts`);
		const stdout = await run([
			"--mode", "json", "--no-session", "--offline", "--no-prewalk", "--no-title", "--no-lsp",
			"--no-skills", "--no-rules", "--no-context-files", "--tools", "read", "--approval-mode", "always-ask",
			"--model", "spotlight-recorder-smoke/scripted", "--extension", provider,
			...(mode === "baseline" ? ["--no-extensions"] : []), prompt,
		], `${mode} turn`, { ...env, ...recorderEnv, SPOTLIGHT_SMOKE_PROMPT_DIGESTS: promptDigests });
		const events: Event[] = stdout.trimEnd().split(/\r?\n/).map(line => JSON.parse(line));
		assert.deepEqual(events.filter(event => event.type === "tool_execution_start")
			.map(event => [event.toolName, event.toolCallId]), [["read", readId]], `${mode}: expected exactly one native read`);
		const result = events.find(event => event.type === "message_end" && event.message?.role === "toolResult"
			&& event.message.toolCallId === readId)?.message;
		assert.equal(result?.isError, false, `${mode}: the native read did not succeed`);
		assert.equal(result.content.find(block => block.type === "text")?.text?.trimEnd(), body, `${mode}: the read body changed`);
		assert.ok(events.some(event => event.type === "message_end" && event.message?.role === "assistant" &&
			event.message.content.some(block => block.type === "text" && block.text === "Offline recorder smoke complete.")),
		`${mode}: the scripted assistant did not complete`);
		return readFileSync(promptDigests, "utf8");
	}

	function assertPrivateCapture(capture: string, ...extraMarkers: string[]) {
		const portableCapture = capture.replaceAll("\\\\", "/");
		for (const marker of [textMarker, prompt, inputIntent, inputFile, readId, cwd.replaceAll("\\", "/"), ...extraMarkers]) {
			assert.ok(!portableCapture.includes(marker), "The recorder wrote raw turn data or a credential");
		}
		assert.doesNotMatch(capture, /"(?:text|content|observation|intent|prompt|user|source|args|path|cwd|authorization|token)"\s*:/i);
	}

	const enabledEnv = { SPOTLIGHT_TRAIN: "spotlight" };
	const baselineOut = join(root, "baseline.jsonl");
	const baseline = await turn("baseline", { ...enabledEnv, SPOTLIGHT_TRAIN_OUT: baselineOut });
	assert.ok(!existsSync(baselineOut), "Baseline unexpectedly recorded with extension discovery off");
	const disabledOut = join(root, "disabled.jsonl");
	const disabled = await turn("disabled", { SPOTLIGHT_TRAIN_OUT: disabledOut });
	assert.ok(!existsSync(disabledOut), "Installing the recorder must not enable it");
	assert.equal(disabled, baseline, "Disabled recorder changed the model's system prompts");

	const enabledOut = join(root, "enabled.jsonl");
	const enabled = await turn("enabled", { ...enabledEnv, SPOTLIGHT_TRAIN_OUT: enabledOut });
	assert.equal(enabled, baseline, "Enabled recorder changed the model's system prompts");
	assert.ok(existsSync(enabledOut), "OMP discovered no active recorder from the installed package");
	const captured = readFileSync(enabledOut, "utf8");
	const rows: Record<string, unknown>[] = captured.trimEnd().split(/\r?\n/).map(line => JSON.parse(line));
	assert.ok(rows.some(row => row.tool === "read" && row.status === "untraced"), "No untraced native read was recorded");
	assertPrivateCapture(captured);

	// Exercise real deterministic upstream Spotlight. Offline, no account or ranking service.
	const upstreamOut = join(root, "upstream.jsonl");
	await turn("upstream", { ...enabledEnv, SPOTLIGHT_TRAIN_OUT: upstreamOut, PI_SPOTLIGHT_EXPERIMENT: "1" });
	const trace = JSON.parse(readFileSync(upstreamOut, "utf8").trim());
	assert.ok(trace.status === "traced" || trace.status === "score-free", "Expected native Spotlight trace, not an inferred ranking");
	assert.equal(trace.tool, "read");
	assert.ok(trace.spotlight.inTokens > 0 && trace.spotlight.outTokens > 0);
	assert.equal(trace.observation, undefined);

	const token = "synthetic-recorder-collector-token-only";
	const rankingsFile = join(root, "collector-rankings.jsonl");
	const observationsFile = join(root, "collector-observations.jsonl");
	let attemptedUpstream = false;
	const collector = startCollector({
		file: rankingsFile,
		port: 0,
		observer: { file: observationsFile, token },
		transport: (async () => {
			attemptedUpstream = true;
			throw new Error("Observer capture must not call the upstream ranking service");
		}) as typeof fetch,
	});
	closeCollector = () => collector.close();

	// Model a reverse tunnel at the TCP level: the collector receives the relay's Host header unchanged.
	const loopback = "127.0.0.1";
	const collectorPort = Number(new URL(collector.url).port);
	const sockets = new Set<Socket>();
	let relayConnections = 0;
	const relay = createServer(remote => {
		relayConnections++;
		const local = createConnection(collectorPort, loopback);
		for (const socket of [remote, local]) {
			sockets.add(socket);
			socket.once("close", () => sockets.delete(socket));
		}
		remote.on("error", () => local.destroy());
		local.on("error", () => remote.destroy());
		remote.pipe(local).pipe(remote);
	});
	await once(relay.listen(0, loopback), "listening");
	closeRelay = async () => {
		const closed = once(relay, "close");
		for (const socket of sockets) socket.destroy();
		relay.close();
		await closed;
	};
	const address = relay.address();
	assert.ok(address && typeof address !== "string");
	const remoteEnv = {
		SPOTLIGHT_TRAIN_URL: `http://${loopback}:${address.port}/v1/observations`,
		SPOTLIGHT_COLLECTOR_TOKEN: token,
	};
	const remoteDisabled = await turn("remote-disabled", remoteEnv);
	assert.equal(remoteDisabled, baseline, "Remote configuration changed the model's system prompts before opt-in");
	assert.equal(relayConnections, 0, "Remote recorder connected before opt-in");
	assert.equal(readFileSync(observationsFile, "utf8"), "", "Remote capture was not opt-in");

	const remote = await turn("remote", { ...remoteEnv, ...enabledEnv });
	assert.equal(remote, baseline, "Remote recorder changed the model's system prompts");
	assert.ok(!attemptedUpstream, "Observer capture attempted to use ranking transport");
	assert.equal(readFileSync(rankingsFile, "utf8"), "", "Observer events leaked into ranking captures");
	assert.ok(!existsSync(join(home, ".omp", "spotlight-training")), "Remote recorder wrote to the default local capture directory");
	const observed = readFileSync(observationsFile, "utf8");
	assert.ok(observed.trim(), "Collector did not record the native read");
	assertPrivateCapture(observed, token);
	const observations: Record<string, unknown>[] = observed.trimEnd().split(/\r?\n/).map(line => JSON.parse(line));
	assert.deepEqual(observations.map(({ tool, status }) => ({ tool, status })), [{ tool: "read", status: "untraced" }]);
	await turn("remote-upstream", { ...remoteEnv, ...enabledEnv, PI_SPOTLIGHT_EXPERIMENT: "1" });
	const updated = readFileSync(observationsFile, "utf8");
	assertPrivateCapture(updated, token);
	const received = updated.trim().split("\n").map(line => JSON.parse(line));
	assert.equal(received.length, 2);
	assert.equal(received[1].tool, "read");
	assert.ok(received[1].spotlight.inTokens > 0);
	await turn("remote-full", { ...remoteEnv, SPOTLIGHT_TRAIN: "full" });
	const events = readFileSync(observationsFile, "utf8").trim().split("\n").slice(2).map(line => JSON.parse(line));
	assert.deepEqual(events.map(row => row.event.type), ["tool_execution_start", "tool_result", "tool_execution_end"]);
	assert.ok(events.every(row => row.version === 2 && row.agent.kind === "main"));
	assert.ok(events[1].event.content[0].text.includes(textMarker));
	assert.deepEqual(events[1].event.content, events[2].event.result.content);
	assert.ok(!attemptedUpstream);

	const lan = testTLS(root);
	if (!lan) return t.diagnostic("OpenSSL unavailable; HTTPS observer not exercised");
	const tlsFile = join(root, "tls-observations.jsonl");
	const tls = startCollector({ port: 0, lan, file: join(root, "tls-scores.jsonl"), observer: { token, file: tlsFile },
		transport: async () => { attemptedUpstream = true; throw Error("Unexpected ranking request"); } });
	try {
		const opts = { ...remoteEnv, ...enabledEnv, SPOTLIGHT_TRAIN_URL: new URL("/v1/observations", tls.url).href };
		assert.equal(await turn("untrusted", opts), baseline);
		assert.equal(readFileSync(tlsFile, "utf8"), "", "Untrusted certificate was accepted");
		assert.equal(await turn("trusted", { ...opts, NODE_EXTRA_CA_CERTS: lan.cert }), baseline);
		const capture = readFileSync(tlsFile, "utf8");
		assertPrivateCapture(capture, token);
		assert.equal(JSON.parse(capture).tool, "read");
		assert.ok(!attemptedUpstream);
	} finally { await tls.close(); }
});
