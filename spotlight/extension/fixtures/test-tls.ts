import { execFileSync } from "node:child_process";
import { writeFileSync } from "node:fs";
import { join } from "node:path";

export function testTLS(dir: string) {
	const cert = join(dir, "test.crt"), key = join(dir, "test.key");
	const config = join(dir, "openssl.cnf");
	writeFileSync(config, "[req]\ndistinguished_name=dn\n[dn]\n");
	try {
		execFileSync("openssl", ["req", "-config", config, "-x509", "-newkey", "rsa:2048", "-nodes", "-days", "1", "-subj", "/CN=localhost", "-addext", "subjectAltName=IP:127.0.0.1", "-keyout", key, "-out", cert], { stdio: "ignore" });
	} catch (err) {
		if (err instanceof Error && "code" in err && err.code === "ENOENT") return;
		throw err;
	}
	return { host: "127.0.0.1", client: "127.0.0.1", cert, key };
}
