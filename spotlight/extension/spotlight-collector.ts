/** Run separately with Bun. The recorder plugin never starts a network listener. */
import { createHmac, randomBytes, randomUUID } from "node:crypto";
import { closeSync, ftruncateSync, lstatSync, mkdirSync, openSync, realpathSync, writeSync } from "node:fs";
import { homedir } from "node:os";
import { dirname, isAbsolute, join, relative, resolve, sep } from "node:path";
import { fileURLToPath } from "node:url";
import { zstdDecompressSync } from "node:zlib";

const upstream = "https://cloud.stencil.so/v1/spotlight";
const limit = 32 * 1024 * 1024;
const route = "/v1/spotlight";
// Runtime provided by Bun; no SDK or dependencies to install on the collection host.
interface Listener { port: number; stop(): Promise<void> }
declare const Bun: {
	serve(options: { hostname: string; port: number; maxRequestBodySize: number; idleTimeout: number;
		fetch(request: Request): Promise<Response>; error(): Response }): Listener;
};

interface Options {
	file: string;
	port?: number;
	includeState?: boolean;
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

export function startCollector({ file, port = 8787, includeState = false, transport = fetch, write = writeSync }: Options) {
	const salt = randomBytes(32);
	const fd = openPrivate(file);
	let written = 0, stopped = false;
	let server: Listener;
	async function forward(req: Request): Promise<Response> {
		if (req.headers.get("host") !== `127.0.0.1:${server.port}` || req.headers.has("origin")) return new Response(null, { status: 403 });
		if (req.url !== `http://127.0.0.1:${server.port}${route}`) return new Response(null, { status: 404 });
		if (req.method !== "POST" && req.method !== "GET") return new Response(null, { status: 405 });
		const auth = req.headers.get("authorization");
		if (!auth || !/^Bearer \S+$/i.test(auth)) return new Response(null, { status: 401 });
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
		if (!body || result.status !== 200 || stopped) return new Response(result.body, init);
		const bytes = new Uint8Array(await result.arrayBuffer());
		if (stopped) return new Response(bytes, init);
		const ms = Math.round(performance.now() - start);
		try {
			const data = sample(body, headers.get("content-encoding"), bytes, includeState);
			if (data) {
				const session = headers.get("x-session-id");
				const sessionId = session ? createHmac("sha256", salt).update(session).digest("hex").slice(0, 32) : null;
				const line = JSON.stringify({ timestamp: new Date().toISOString(), sessionId, requestId: outgoing.get("x-request-id"), ms, ...data }) + "\n";
				if (!line.includes(auth.slice(7))) {
					try {
						const length = Buffer.byteLength(line);
						if (write(fd, line) !== length) throw Error("Short write");
						written += length;
					} catch {
						stopped = true;
						console.error("Spotlight capture stopped: file write failed. Requests will still be forwarded.");
						ftruncateSync(fd, written);
					}
				}
			}
		} catch { /* Undecodable samples are not training examples. */ }
		return new Response(bytes, init);
	}
	try {
		server = Bun.serve({ hostname: "127.0.0.1", port, idleTimeout: 35, maxRequestBodySize: limit, fetch: forward,
			error: () => new Response("Spotlight upstream unavailable", { status: 502 }) });
	} catch (error) {
		closeSync(fd);
		throw error;
	}
	return { url: `http://127.0.0.1:${server.port}${route}`, async close() { await server.stop(); closeSync(fd); } };
}

if (process.argv[1] && resolve(process.argv[1]) === fileURLToPath(import.meta.url)) {
	try {
		const custom = process.env.SPOTLIGHT_COLLECTOR_OUT;
		const dir = join(homedir(), ".omp", "spotlight-training");
		if (!custom) mkdirSync(dir, { recursive: true, mode: 0o700 });
		const file = custom || join(dir, `spotlight-scores-${randomUUID()}.jsonl`);
		const includeState = process.env.SPOTLIGHT_COLLECTOR_STATE === "1";
		const collector = startCollector({ file, includeState });
		console.log(`Listening on ${collector.url}; state ${includeState ? "included" : "omitted"}; writing ${file}`);
		const stop = async () => { await collector.close(); process.exit(0); };
		process.once("SIGINT", stop);
		process.once("SIGTERM", stop);
	} catch {
		console.error("Collector not started. Check loopback port 8787 and a new .jsonl path in a private directory outside the checkout.");
		process.exitCode = 1;
	}
}
