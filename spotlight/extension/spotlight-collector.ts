/** Run separately with Bun. The recorder plugin never starts a network listener. */
import { createHmac, randomBytes, randomUUID, timingSafeEqual } from "node:crypto";
import { closeSync, ftruncateSync, lstatSync, mkdirSync, openSync, readFileSync, realpathSync, writeSync } from "node:fs";
import { isIPv4 } from "node:net";
import { homedir } from "node:os";
import { dirname, isAbsolute, join, relative, resolve, sep } from "node:path";
import { fileURLToPath } from "node:url";
import { zstdDecompressSync } from "node:zlib";

const upstream = "https://cloud.stencil.so/v1/spotlight";
const limit = 32 * 1024 * 1024;
const route = "/v1/spotlight";
// Runtime provided by Bun; no SDK or dependencies to install on the collection host.
interface Listener { port: number; stop(): Promise<void>; requestIP(req: Request): { address: string } | null }
declare const Bun: {
	serve(options: { hostname: string; port: number; maxRequestBodySize: number; idleTimeout: number;
		tls?: { cert: Buffer; key: Buffer }; fetch(request: Request): Promise<Response>; error(): Response }): Listener;
};

interface Options {
	file: string;
	port?: number;
	lan?: { host: string; client: string; cert: string; key: string };
	includeState?: boolean;
	observer?: { file: string; token: string };
	transport?: typeof fetch;
	write?: (fd: number, data: string) => number;
}

function openPrivate(file: string) {
	if (!isAbsolute(file) || !file.endsWith(".jsonl")) throw Error("Expected absolute JSONL path");
	const parent = dirname(resolve(file));
	if (realpathSync(parent) !== parent) throw Error("Use a canonical directory");
	const cwd = realpathSync(process.cwd());
	const rel = relative(cwd, parent);
	if (!isAbsolute(rel) && rel !== ".." && !rel.startsWith(`..${sep}`) &&
		!(cwd === realpathSync(homedir()) && parent === join(cwd, ".omp", "spotlight-training"))) {
		throw Error("Output inside working directory");
	}
	for (let path = parent; ; path = dirname(path)) {
		if (lstatSync(join(path, ".git"), { throwIfNoEntry: false })) throw Error("Output in Git checkout");
		if (dirname(path) === path) break;
	}
	const stat = lstatSync(parent);
	if (process.platform !== "win32" && (stat.uid !== process.getuid!() || (stat.mode & 0o077))) throw Error("Use a private directory");
	return openSync(file, "wx", 0o600);
}

// Keep only the labeled protocol fields. A malformed sample must not alter the response.
function sample(bytes: Uint8Array, encoding: string | null, response: Uint8Array, includeState: boolean) {
	if (encoding === "zstd") bytes = zstdDecompressSync(bytes, { maxOutputLength: limit });
	else if (encoding && encoding !== "identity") return;
	const decoder = new TextDecoder("utf-8", { fatal: true });
	const { model, source, items, questions, thinking, state } = JSON.parse(decoder.decode(bytes));
	const reply = JSON.parse(decoder.decode(response));
	if (typeof model !== "string" || typeof source !== "string" || typeof reply?.model !== "string" ||
		!Array.isArray(items) || !items.length || !items.every(item => typeof item === "string") ||
		!questions || typeof questions !== "object" || Array.isArray(questions)) return;
	const ids = Object.keys(questions);
	if (!ids.length || ids.length > 32 || !reply.answers || Array.isArray(reply.answers) || Object.keys(reply.answers).length !== ids.length) return;
	const probes: Record<string, { probe: string }> = Object.create(null);
	const answers: Record<string, { scores: number[] }> = Object.create(null);
	for (const id of ids) {
		const probe = questions[id]?.probe;
		const scores = reply.answers[id]?.scores;
		if (typeof probe !== "string" || !Array.isArray(scores) || scores.length !== items.length ||
			!scores.every(s => Number.isFinite(s) && s >= 0 && s <= 1)) return;
		probes[id] = { probe };
		answers[id] = { scores };
	}
	const tokens = reply.usage?.input_tokens;
	return {
		request: { model, source, items, questions: probes, thinking: typeof thinking === "string" ? thinking : undefined,
			state: includeState ? state : undefined },
		reply: { model: reply.model, answers, usage: Number.isSafeInteger(tokens) ? { input_tokens: tokens } : undefined },
	};
}

// A separate, authenticated sink for recorder JSONL. This route never calls Stencil.
const MAX_ROW = 16 * 1024 * 1024;
const metadataKeys = ["version", "at", "callId", "sessionId", "tool", "status", "spotlight", "observation", "agentKind"];
const observationKeys = ["tool", "intent", "source", "args", "text", "lines"];
const traceKeys = ["steps", "holdout", "scoreFree", "model", "thinking", "inChars", "outChars", "plainChars", "inTokens", "outTokens", "plainTokens", "savedTokens", "cappedTokens", "lines", "start", "heat", "why"];

function onlyFields(value: unknown, keys: string[]): value is Record<string, unknown> {
	return !!value && typeof value === "object" && !Array.isArray(value) && Object.keys(value).every(key => keys.includes(key));
}

function validText(value: unknown) {
	return onlyFields(value, observationKeys) && (value.tool === "read" || value.tool === "grep") &&
		typeof value.text === "string" && value.text.length <= 16384 && typeof value.source === "string" &&
		typeof value.intent === "string" && Number.isSafeInteger(value.lines) &&
		onlyFields(value.args, ["path", "pattern", "case", "skip"]) && typeof value.args.path === "string" &&
		Object.values(value.args).every(v => ["string", "boolean", "number"].includes(typeof v));
}

function validRow(value: unknown) {
	if (onlyFields(value, ["version", "at", "sessionId", "agent", "event"]) && value.version === 2) {
		const { agent, event } = value;
		if (!agent || typeof agent !== "object" || !("kind" in agent) || !event || typeof event !== "object") return false;
		return (agent.kind === "main" || agent.kind === "sub") && Number.isSafeInteger(value.at) && typeof value.sessionId === "string" &&
			"type" in event && typeof event.type === "string" && ["tool_execution_start", "tool_result", "tool_execution_end"].includes(event.type) &&
			"toolName" in event && typeof event.toolName === "string" && "toolCallId" in event && typeof event.toolCallId === "string";
	}
	const meta = onlyFields(value, metadataKeys);
	if (!meta && !onlyFields(value, [...observationKeys, "at", "callId", "sessionId"])) return false;
	const { at, callId, sessionId, ...rest } = value;
	if (!Number.isSafeInteger(at) || typeof callId !== "string" || !/^[a-f0-9]{32}$/.test(callId) ||
		typeof sessionId !== "string" || !/^[a-f0-9]{32}$/.test(sessionId)) return false;
	if (!meta) return validText(rest);
	const { version, tool, status, spotlight, observation } = rest;
	if (rest.agentKind !== undefined && rest.agentKind !== "main" && rest.agentKind !== "sub") return false;
	if (version !== 1 || typeof tool !== "string" || !/^[a-z_]{1,32}$/.test(tool) || typeof status !== "string" ||
		!["error", "untraced", "ranked", "score-free", "traced"].includes(status)) return false;
	if (observation !== undefined && !validText(observation)) return false;
	if (spotlight === undefined) return status === "error" || status === "untraced";
	return onlyFields(spotlight, traceKeys) && Object.entries(spotlight).every(([key, item]) => key === "steps"
		? Array.isArray(item) && item.every(step => typeof step === "string")
		: ["string", "boolean", "number"].includes(typeof item));
}

// Keep independent write positions: a full or broken observation file must never stop scoring.
interface CaptureSink { readonly stopped: boolean; append(line: string): boolean; close(): void }
function sink(path: string, write: (fd: number, data: string) => number): CaptureSink {
	const fd = openPrivate(path);
	let written = 0, stopped = false;
	return {
		get stopped() { return stopped; },
		append(line: string) {
			if (stopped) return false;
			try {
				const length = Buffer.byteLength(line);
				if (write(fd, line) !== length) throw Error("Short write");
				written += length;
				return true;
			} catch {
				stopped = true;
				console.error("Spotlight capture file write failed. Ranking requests will still be forwarded.");
				try { ftruncateSync(fd, written); } catch { /* The failed device may also refuse rollback. */ }
				return false;
			}
		},
		close() { closeSync(fd); },
	};
}

export function startCollector({ file, port = 8787, lan, includeState = false, observer, transport = fetch, write = writeSync }: Options) {
	const hostname = lan?.host ?? "127.0.0.1";
	const protocol = lan ? "https" : "http";
	if (lan) {
		for (const ip of [hostname, lan.client]) {
			if (!isIPv4(ip) || !/^(?:127\.0\.0\.1$|10\.|192\.168\.|172\.(?:1[6-9]|2\d|3[01])\.)/.test(ip)) {
				throw Error("Expected a private IPv4 address");
			}
		}
	}
	const tls = lan ? { cert: readFileSync(lan.cert), key: readFileSync(lan.key) } : undefined;
	if (observer && !/^[A-Za-z0-9_-]{32,128}$/.test(observer.token)) throw Error("Invalid observer token");
	const salt = randomBytes(32);
	const scores = sink(file, write);
	const expected = observer ? Buffer.from(`Bearer ${observer.token}`) : undefined;
	let observations: CaptureSink | undefined;
	let server: Listener;
	async function forward(req: Request): Promise<Response> {
		const host = req.headers.get("host");
		if (!host || req.headers.has("origin")) return new Response(null, { status: 403 });
		// In LAN mode check the actual socket peer, never a client-supplied forwarding header.
		if (lan ? host !== `${hostname}:${server.port}` || server.requestIP(req)?.address !== lan.client
			: !/^127\.0\.0\.1:\d{1,5}$/.test(host)) return new Response(null, { status: 403 });
		const auth = req.headers.get("authorization") ?? "";
		const isObserver = expected && Buffer.byteLength(auth) === expected.length && timingSafeEqual(expected, Buffer.from(auth));
		if (observations && observer && req.url === `${protocol}://${host}/v1/observations`) {
			if (req.method !== "POST") return new Response(null, { status: 405 });
			if (!isObserver) return new Response(null, { status: 401 });
			if (req.headers.get("content-type") !== "application/json" || req.headers.has("content-encoding")) return new Response(null, { status: 415 });
			const length = Number(req.headers.get("content-length"));
			if (!Number.isSafeInteger(length) || length < 1) return new Response(null, { status: 411 });
			if (length > MAX_ROW) return new Response(null, { status: 413, headers: { connection: "close" } });
			const row: unknown = await req.json().catch(() => null);
			if (!validRow(row)) return new Response(null, { status: 400 });
			const line = JSON.stringify(row) + "\n";
			if (line.includes(observer.token)) return new Response(null, { status: 400 });
			return new Response(null, { status: observations.append(line) ? 204 : 507 });
		}
		if (req.url !== `${protocol}://${host}${route}`) return new Response(null, { status: 404 });
		if (isObserver) return new Response(null, { status: 403 });
		if (req.method !== "POST" && req.method !== "GET") return new Response(null, { status: 405 });
		if (!/^Bearer \S+$/i.test(auth)) return new Response(null, { status: 401 });
		const headers = new Headers({ authorization: auth, "accept-encoding": "identity" });
		for (const name of ["content-type", "content-encoding", "x-stencil-client", "x-session-id", "user-agent"]) {
			const value = req.headers.get(name);
			if (value) headers.set(name, value);
		}
		const body = req.method === "POST" ? new Uint8Array(await req.arrayBuffer()) : undefined;
		const start = performance.now();
		const result = await transport(upstream, { method: req.method, headers, body, redirect: "manual",
			signal: AbortSignal.any([req.signal, AbortSignal.timeout(30000)]) });
		const outgoing = new Headers(result.headers);
		// Never redirect a bearer-bearing client or forward stale transfer metadata.
		for (const name of ["location", "set-cookie", "connection", "keep-alive", "transfer-encoding", "content-length", "content-encoding"]) outgoing.delete(name);
		const init = { status: result.status, statusText: result.statusText, headers: outgoing };
		if (!body || result.status !== 200 || scores.stopped) return new Response(result.body, init);
		const bytes = new Uint8Array(await result.arrayBuffer());
		if (scores.stopped) return new Response(bytes, init);
		const ms = Math.round(performance.now() - start);
		try {
			const data = sample(body, headers.get("content-encoding"), bytes, includeState);
			if (data) {
				const session = headers.get("x-session-id");
				const sessionId = includeState ? session : session ? createHmac("sha256", salt).update(session).digest("hex").slice(0, 32) : null;
				const line = JSON.stringify({ timestamp: new Date().toISOString(), sessionId, requestId: outgoing.get("x-request-id"), ms, ...data }) + "\n";
				if (!line.includes(auth.slice(7)) && (!observer || !line.includes(observer.token))) scores.append(line);
			}
		} catch { /* Undecodable samples are not training examples. */ }
		return new Response(bytes, init);
	}
	try {
		if (observer) observations = sink(observer.file, write);
		server = Bun.serve({ hostname, tls, port, idleTimeout: 35, maxRequestBodySize: limit, fetch: forward,
			error: () => new Response("Spotlight upstream unavailable", { status: 502 }) });
	} catch (error) {
		scores.close();
		observations?.close();
		throw error;
	}
	return { url: `${protocol}://${hostname}:${server.port}${route}`, async close() {
		await server.stop();
		scores.close();
		observations?.close();
	} };
}

if (process.argv[1] && resolve(process.argv[1]) === fileURLToPath(import.meta.url)) {
	try {
		const custom = process.env.SPOTLIGHT_COLLECTOR_OUT;
		const dir = join(homedir(), ".omp", "spotlight-training");
		if (!custom) mkdirSync(dir, { recursive: true, mode: 0o700 });
		const file = custom || join(dir, `spotlight-scores-${randomUUID()}.jsonl`);
		const includeState = process.env.SPOTLIGHT_COLLECTOR_STATE === "1";
		const token = process.env.SPOTLIGHT_COLLECTOR_TOKEN;
		const observer = token === undefined ? undefined : { token, file: join(dirname(file), `spotlight-train-${randomUUID()}.jsonl`) };
		const { SPOTLIGHT_COLLECTOR_HOST: host, SPOTLIGHT_COLLECTOR_CLIENT: client,
			SPOTLIGHT_COLLECTOR_CERT: cert, SPOTLIGHT_COLLECTOR_KEY: key } = process.env;
		const configured = [host, client, cert, key].some(value => value !== undefined);
		const lan = host && client && cert && key ? { host, client, cert, key } : undefined;
		if (configured && !lan) throw Error("Incomplete LAN configuration");
		const collector = startCollector({ file, includeState, observer, lan });
		if (observer) console.log(`Authenticated observations enabled; writing ${observer.file}`);
		console.log(`Listening on ${collector.url}; state ${includeState ? "included" : "omitted"}; writing ${file}`);
		const stop = async () => { await collector.close(); process.exit(0); };
		process.once("SIGINT", stop);
		process.once("SIGTERM", stop);
	} catch {
		console.error("Collector not started. Check port 8787, output directory, observer token and, for LAN, both private IPv4 addresses and TLS certificate/key files.");
		process.exitCode = 1;
	}
}
