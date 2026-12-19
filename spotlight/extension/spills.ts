import { createHash, randomBytes, randomUUID } from "node:crypto";
import {
	closeSync, linkSync, lstatSync, mkdirSync, openSync, readdirSync, realpathSync, rmdirSync,
	statSync, unlinkSync, writeFileSync, type Stats,
} from "node:fs";
import { homedir } from "node:os";
import { dirname, isAbsolute, join, relative, resolve, sep } from "node:path";

const DEFAULT_BYTES = 64 * 1024 * 1024;
const DEFAULT_AGE_MS = 7 * 24 * 60 * 60 * 1_000;
// Keep previously issued absolute paths recoverable and counted against quota.
const SESSION = /^(?:[\w-]{22}|[0-9a-f]{64})$/;
const UUID = "[0-9a-f]{8}-[0-9a-f]{4}-4[0-9a-f]{3}-[89ab][0-9a-f]{3}-[0-9a-f]{12}";
const ID = `(?:[A-Za-z0-9_-]{22}|${UUID})`;
const SPILL = new RegExp(`^${ID}\\.txt$`);
const TEMP = new RegExp(`^\\.pending-([1-9][0-9]{0,9})-(${ID})$`);
const LEASE = new RegExp(`^\\.active-([1-9][0-9]{0,9})-${UUID}$`);
const CLAIM = new RegExp(`^\\.spotlight-txn-([1-9][0-9]{0,9})-${UUID}$`);
const OWNER = ".spotlight-session-v1";
const WINDOWS = process.platform === "win32";

function within(root: string, path: string): boolean {
	const local = relative(root, path);
	return local !== ".." && !local.startsWith(`..${sep}`) && !isAbsolute(local);
}

function localAbsolute(path: string): boolean {
	return isAbsolute(path) && !/^[\\/]{2}/.test(path) &&
		(!WINDOWS || /^[a-z]:[\\/]/i.test(path)) &&
		!/[\x00-\x1f\x7f:]/.test(WINDOWS ? path.slice(2) : path);
}

function safeWindowsRoot(path: string): boolean {
	const profile = homedir();
	return localAbsolute(profile) && within(profile, path) && relative(profile, path) !== "" &&
		!/(?:[. ](?=[\\/]|$)|[<>"|?*]|(?:^|[\\/])(?:CON|PRN|AUX|NUL|COM[1-9¹²³]|LPT[1-9¹²³])(?:[.]|[\\/]|$))/i.test(path);
}

function lstat(path: string): Stats | undefined {
	return lstatSync(path, { throwIfNoEntry: false });
}

function privateMode(stat: Stats): boolean {
	// On Windows the per-user directory inherits the profile ACL; chmod is not an ACL API.
	return !process.getuid || (stat.uid === process.getuid() && (stat.mode & 0o077) === 0);
}

function ownedFile(stat: Stats | undefined): stat is Stats {
	return !!stat?.isFile() && stat.nlink === 1 && privateMode(stat);
}

function safeAncestor(stat: Stats): boolean {
	return stat.isDirectory() && (!process.getuid ||
		((stat.uid === 0 || stat.uid === process.getuid()) &&
			((stat.mode & 0o022) === 0 || (stat.mode & 0o1000) !== 0)));
}

function sessionKey(sessionId: string): string {
	return createHash("sha256").update(sessionId, "utf16le").digest().subarray(0, 16).toString("base64url");
}

function alive(pid: number): boolean {
	if (pid === process.pid) return true;
	if (pid > 0x7fffffff) return true;
	try { process.kill(pid, 0); }
	catch (error) { return (error as NodeJS.ErrnoException).code !== "ESRCH"; }
	return true;
}

function remove(path: string): void {
	try { unlinkSync(path); }
	catch (error) { if ((error as NodeJS.ErrnoException).code !== "ENOENT") throw error; }
}

function marker(path: string): void {
	closeSync(openSync(path, "wx", 0o600));
}

export class SpillStore {
	readonly #dir: string;
	readonly #root: string;
	readonly #maxBytes: number;
	readonly #maxAgeMs: number;
	readonly #leases = new Map<string, string>();

	constructor(options: { dir?: string; maxBytes?: number; maxAgeMs?: number } = {}) {
		this.#dir = options.dir ?? join(homedir(), ".omp", "spotlight-spills");
		this.#root = resolve(this.#dir);
		this.#maxBytes = options.maxBytes ?? DEFAULT_BYTES;
		this.#maxAgeMs = options.maxAgeMs ?? DEFAULT_AGE_MS;
		if (!Number.isSafeInteger(this.#maxBytes) || this.#maxBytes < 0 ||
			!Number.isSafeInteger(this.#maxAgeMs) || this.#maxAgeMs < 0) {
			throw new Error("Invalid Spotlight spill retention limits");
		}
	}

	reserve(sessionId: string, cwd: string): { id: string; path: string; publish(text: string): void } {
		const session = sessionKey(sessionId);
		const id = randomBytes(16).toString("base64url");
		const path = join(this.#root, session, `${id}.txt`);
		return { id, path, publish: text => this.#publish(session, id, path, cwd, text) };
	}

	resume(sessionId: string, cwd: string): void {
		const session = sessionKey(sessionId);
		if (!this.#prepareRoot(cwd, false)) return;
		const legacy = createHash("sha256").update(sessionId, "utf16le").digest("hex");
		const existing = [session, legacy].filter(key => !this.#leases.has(key) && this.#session(key, false));
		if (existing.length) this.#transaction(() => {
			for (const key of existing) if (this.#session(key, false)) this.#lease(key);
		});
	}

	close(): void {
		// Release only our leases, never the history they protected. A store can be reused after close.
		if (!this.#leases.size) return;
		if (!this.#privateRoot()) { this.#leases.clear(); return; }
		for (const [session, path] of this.#leases) {
			if (this.#session(session, false) && ownedFile(lstat(path))) remove(path);
			this.#leases.delete(session);
		}
	}

	isSpill(path: string, cwd: string): boolean {
		if (!path) return false;
		if (WINDOWS && /^\\\\\?\\[a-z]:\\/i.test(path)) path = path.slice(4);
		if (path === "~" || /^~[\\/]/.test(path)) path = homedir() + path.slice(1);
		path = isAbsolute(path) ? path : cwd + sep + path;
		if (!localAbsolute(path)) return false;
		if (within(this.#root, path)) return true;
		try {
			// Use the longest existing prefix so an expired spill still bypasses through a directory alias.
			const root = realpathSync.native(this.#root);
			let existing = path;
			while (true) {
				try {
					if (within(root, realpathSync.native(existing))) return true;
					break;
				} catch (error) {
					const parent = dirname(existing);
					if ((error as NodeJS.ErrnoException).code !== "ENOENT" || parent === existing) return false;
					existing = parent;
				}
			}
			if (existing !== path) return false;
			const target = statSync(path, { bigint: true });
			if (!target.isFile() || target.nlink < 2n) return false;
			// Hard links have no canonical path. Check inode identity only for multiply linked files.
			for (const session of readdirSync(root, { withFileTypes: true })) {
				if (!session.isDirectory() || !SESSION.test(session.name)) continue;
				const dir = join(root, session.name);
				if (!ownedFile(lstat(join(dir, OWNER)))) continue;
				for (const entry of readdirSync(dir, { withFileTypes: true })) {
					if (!entry.isFile() || !SPILL.test(entry.name)) continue;
					const spill = lstatSync(join(dir, entry.name), { bigint: true, throwIfNoEntry: false });
					if (spill?.isFile() && spill.ino === target.ino && spill.dev === target.dev) return true;
				}
			}
		} catch { /* A missing or inaccessible candidate is not a known alias. */ }
		return false;
	}

	#prepareRoot(cwd: string, create: boolean): boolean {
		const workspace = realpathSync.native(cwd);
		if (!localAbsolute(this.#dir) || /[\[\]]/.test(this.#root) || (WINDOWS && !safeWindowsRoot(this.#root)) ||
			within(resolve(cwd), this.#root) || within(workspace, this.#root) || within(this.#root, workspace)) {
			throw new Error("Unsafe Spotlight spill path");
		}
		const missing: string[] = [];
		let canonicalChecked = false;
		for (let path = this.#root; ; path = dirname(path)) {
			const stat = lstat(path);
			if (!stat) {
				if (!create) return false;
				missing.push(path);
			} else {
				if (!safeAncestor(stat) || lstat(join(path, ".git"))) throw new Error("Unsafe Spotlight spill ancestor");
				if (!canonicalChecked) {
					// Before mkdir, reject symlink parents and Windows short-name aliases.
					if (relative(path, realpathSync.native(path)) !== "") throw new Error("Aliased Spotlight spill path");
					canonicalChecked = true;
				}
			}
			if (dirname(path) === path) break;
		}
		while (missing.length) mkdirSync(missing.pop()!, { mode: 0o700 });
		if (!this.#privateRoot()) throw new Error("Unsafe Spotlight spill directory");
		return true;
	}

	#privateRoot(): boolean {
		const stat = lstat(this.#root);
		return !!stat?.isDirectory() && privateMode(stat) && relative(this.#root, realpathSync.native(this.#root)) === "";
	}

	#session(session: string, create: boolean): string | undefined {
		const dir = join(this.#root, session);
		const stat = lstat(dir);
		const safe = stat?.isDirectory() && privateMode(stat);
		if (safe && ownedFile(lstat(join(dir, OWNER)))) return dir;
		if (!create) return;
		if (!stat) mkdirSync(dir, { mode: 0o700 });
		else if (!safe || readdirSync(dir).length !== 0) throw new Error("Unowned or unsafe Spotlight session directory");
		marker(join(dir, OWNER));
		return dir;
	}

	#transaction(work: () => void): void {
		// Leave a unique claim before checking peers, so readers of the claim list cannot both enter.
		// A dead claim does not lock the store, and a contended write fails open without a blocking wait.
		const name = `.spotlight-txn-${process.pid}-${randomUUID()}`;
		const path = join(this.#root, name);
		marker(path);
		try {
			for (const entry of readdirSync(this.#root)) {
				if (entry === name) continue;
				const match = CLAIM.exec(entry);
				if (!match) continue;
				const peer = join(this.#root, entry);
				if (!ownedFile(lstat(peer))) continue;
				if (alive(Number(match[1]))) throw new Error("Spotlight spill store is busy");
				remove(peer);
			}
			work();
		} finally {
			// A completed publication is valid even if housekeeping fails.
			try { remove(path); } catch { /* A dead claimant can be swept by a later writer. */ }
		}
	}

	#lease(session: string): void {
		if (this.#leases.has(session)) return;
		const path = join(this.#root, session, `.active-${process.pid}-${randomUUID()}`);
		marker(path);
		this.#leases.set(session, path);
	}

	#prune(protectedSession: string): number {
		const cutoff = Date.now() - this.#maxAgeMs;
		let bytes = 0;
		for (const entry of readdirSync(this.#root, { withFileTypes: true })) {
			if (!entry.isDirectory() || !SESSION.test(entry.name)) continue;
			const dir = this.#session(entry.name, false);
			if (!dir) continue;
			const names = readdirSync(dir);
			let active = entry.name === protectedSession;
			let remaining = names.length;
			for (const name of names) {
				const lease = LEASE.exec(name);
				if (!lease) continue;
				const path = join(dir, name);
				if (!ownedFile(lstat(path))) continue;
				if (alive(Number(lease[1]))) active = true;
				else { remove(path); remaining--; }
			}
			// Remove stale pending links first so their published files can become single-link again.
			for (const name of names) {
				const temp = TEMP.exec(name);
				if (!temp) continue;
				const path = join(dir, name);
				const stat = lstat(path);
				if (!stat?.isFile()) continue;
				if (!active && privateMode(stat) && stat.mtimeMs <= cutoff && !alive(Number(temp[1])) &&
					(stat.nlink === 1 || (stat.nlink === 2 && this.#isPublishedLink(dir, temp[2], path)))) {
					remove(path);
					remaining--;
				} else bytes += stat.size;
			}
			for (const name of names) {
				if (!SPILL.test(name)) continue;
				const path = join(dir, name);
				const stat = lstat(path);
				if (!stat?.isFile()) continue;
				if (!active && ownedFile(stat) && stat.mtimeMs <= cutoff) {
					remove(path);
					remaining--;
				} else bytes += stat.size;
			}
			if (!active && remaining === 1) {
				remove(join(dir, OWNER));
				rmdirSync(dir);
			}
		}
		return bytes;
	}

	#isPublishedLink(dir: string, id: string, temp: string): boolean {
		const pending = lstatSync(temp, { bigint: true });
		const published = lstatSync(join(dir, `${id}.txt`), { bigint: true, throwIfNoEntry: false });
		return !!published?.isFile() && published.dev === pending.dev && published.ino === pending.ino;
	}

	#publish(session: string, id: string, path: string, cwd: string, text: string): void {
		if (/[\uD800-\uDFFF]/u.test(text)) throw new Error("Spotlight spill cannot preserve invalid UTF-16");
		const size = Buffer.byteLength(text);
		if (size > this.#maxBytes) throw new Error("Spotlight spill quota exceeded");
		this.#prepareRoot(cwd, true);
		this.#transaction(() => {
			if (this.#prune(session) > this.#maxBytes - size) throw new Error("Spotlight spill quota exceeded");
			const dir = this.#session(session, true)!;
			const temp = join(dir, `.pending-${process.pid}-${id}`);
			const fd = openSync(temp, "wx", 0o600);
			const leased = this.#leases.has(session);
			try {
				try { writeFileSync(fd, text, "utf8"); }
				finally { closeSync(fd); }
				this.#lease(session);
				// Linking a complete sibling publishes atomically and never replaces the destination.
				linkSync(temp, path);
			} catch (error) {
				if (!leased) {
					const lease = this.#leases.get(session);
					if (lease) { remove(lease); this.#leases.delete(session); }
				}
				throw error;
			} finally {
				try { remove(temp); } catch { /* Never invalidate a published path over temp cleanup. */ }
			}
		});
	}
}
