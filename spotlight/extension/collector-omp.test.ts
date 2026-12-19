import assert from "node:assert/strict";
import { execFile } from "node:child_process";
import { mkdirSync, mkdtempSync, readFileSync, realpathSync, writeFileSync } from "node:fs";
import { rm } from "node:fs/promises";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { test } from "node:test";
import { promisify } from "node:util";
import { startCollector } from "./spotlight-collector";
import { testTLS } from "./fixtures/test-tls";

const exec = promisify(execFile);

type Ranking = {
	model: string;
	source: string;
	items: string[];
	questions: { line: { probe: string } };
	thinking: string;
	state: { task: string; intent: string };
};

for (const secure of [false, true]) test(`installed OMP ranks through the ${secure ? "HTTPS" : "HTTP"} collector`, { timeout: 20_000 }, async t => {
	const root = realpathSync(mkdtempSync(join(tmpdir(), "spotlight-collector-omp-")));
	let closeCollector: (() => Promise<void>) | undefined;
	t.after(async () => {
		try { await closeCollector?.(); }
		finally { await rm(root, { recursive: true, force: true, maxRetries: 5, retryDelay: 100 }); }
	});
	const cwd = join(root, "workspace");
	const home = join(root, "home");
	const agentDir = join(home, ".omp", "agent");
	for (const dir of [cwd, home, agentDir]) mkdirSync(dir, { recursive: true, mode: 0o700 });
	const input = "semaphore.txt";
	const query = "Locate the synthetic azurite semaphore.";
	const lines = ["The synthetic chalk marker is closed.", "The synthetic azurite semaphore is open."];
	const model = "collector-fixture-ranker";
	writeFileSync(join(cwd, input), `${lines.join("\n\n")}\n`);
	writeFileSync(join(agentDir, "config.yml"), [
		`spotlight: { model: ${model}, thinking: low }`,
		"telemetry: { otlpExportEnabled: false }",
		"startup: { checkUpdate: false }",
		"update: { auto: false }",
		'marketplace: { autoUpdate: "off" }',
		"mcp: { shared: false }",
	].join("\n"));

	const fixtureKey = "synthetic-collector-fixture";
	const requestId = "fixture-ranking-request";
	const reply = {
		model: "collector-fixture-ranker-v1",
		answers: { line: { scores: [0.125, 0.875] } },
		usage: { input_tokens: 41 },
	};
	const file = join(root, "rankings.jsonl");
	const forwarded: Ranking[] = [];
	let transportFailure: unknown;
	const lan = secure ? testTLS(root) : undefined;
	if (secure && !lan) return t.skip("OpenSSL unavailable");
	const collector = startCollector({
		file, lan,
		port: 0,
		transport: (async (url, init) => {
			try {
				assert.equal(url, "https://cloud.stencil.so/v1/spotlight");
				assert.equal(init?.method, "POST", "An account probe is not a ranking request");
				assert.ok(init.headers instanceof Headers);
				assert.ok(init.headers.get("authorization") === `Bearer ${fixtureKey}`, "Synthetic bearer was not forwarded");
				assert.ok(init.body instanceof Uint8Array);
				forwarded.push(JSON.parse(new TextDecoder().decode(init.body)));
				return Response.json(reply, { headers: { "x-request-id": requestId, "stencil-cost-usd": "0.007" } });
			} catch (error) {
				transportFailure = error;
				throw error;
			}
		}) as typeof fetch,
	});
	closeCollector = () => collector.close();

	// `omp spot` calls the native ranking client directly, without starting a session or probing account access.
	// Point any fallback Cloud calls and non-loopback HTTP(S) traffic at a local sink; inherit no credentials.
	const sink = "http://127.0.0.1:1";
	const env: NodeJS.ProcessEnv = {
		PATH: process.env.PATH, PATHEXT: process.env.PATHEXT, SystemRoot: process.env.SystemRoot,
		WINDIR: process.env.WINDIR, ComSpec: process.env.ComSpec,
		HOME: home, USERPROFILE: home, APPDATA: home, LOCALAPPDATA: home,
		XDG_CONFIG_HOME: home, XDG_DATA_HOME: home, XDG_CACHE_HOME: home, XDG_STATE_HOME: home,
		TMPDIR: root, TEMP: root, TMP: root, PI_CODING_AGENT_DIR: agentDir,
		OTEL_SDK_DISABLED: "true", NO_COLOR: "1", OMP_DAEMON_IDLE_GRACE_MS: "50",
		HTTP_PROXY: sink, HTTPS_PROXY: sink, ALL_PROXY: sink, NO_PROXY: "127.0.0.1",
		STENCIL_CLOUD_URL: sink, STENCIL_SPOTLIGHT_URL: collector.url, STENCIL_API_KEY: fixtureKey,
		PI_SPOTLIGHT_EXPERIMENT: "1",
	};
	let stdout: string;
	try {
		const rank = () => exec("omp", ["spot", input, "--query", query, "--json"], {
			cwd, env, encoding: "utf8", timeout: 8_000, maxBuffer: 64 * 1024, windowsHide: true,
		});
		if (lan) {
			await assert.rejects(rank(), /certificate|self.signed|tls/i);
			assert.equal(forwarded.length, 0);
			assert.equal(readFileSync(file, "utf8"), "");
			env.NODE_EXTRA_CA_CERTS = lan.cert;
		}
		({ stdout } = await rank());
	} catch (error) {
		if (transportFailure) throw transportFailure;
		if (error instanceof Error && "code" in error && error.code === "ENOENT") return t.skip("OMP executable not found on PATH");
		throw error;
	}
	if (transportFailure) throw transportFailure;
	assert.equal(forwarded.length, 1, "Expected one real ranking POST from OMP");
	const { state, ...request } = forwarded[0];
	assert.equal(request.model, model);
	assert.equal(request.source, `read ${input}`);
	assert.deepEqual(request.items, lines);
	assert.deepEqual(Object.keys(request.questions), ["line"]);
	assert.match(request.questions.line.probe, /\{intent\}/);
	assert.equal(request.thinking, "low");
	assert.deepEqual(state, { task: query, intent: query });

	const rendered = JSON.parse(stdout);
	assert.deepEqual(rendered.scores, [0.125, null, 0.875]);
	assert.equal(rendered.usage.inputTokens, 41);
	assert.equal(rendered.usage.costUsd, 0.007);

	const capture = readFileSync(file, "utf8");
	assert.ok(!capture.includes(fixtureKey), "The captured row contains the synthetic bearer");
	const rows = capture.trimEnd().split(/\r?\n/);
	assert.equal(rows.length, 1);
	const row = JSON.parse(rows[0]);
	assert.deepEqual(row.request, request, "The recorder must preserve the ranking fields but omit state by default");
	assert.deepEqual(row.reply, reply);
	assert.equal(row.requestId, requestId);
	assert.equal(row.sessionId, null, "Standalone ranking has no session ID");
	assert.ok(Number.isFinite(row.ms) && row.ms >= 0);
});
