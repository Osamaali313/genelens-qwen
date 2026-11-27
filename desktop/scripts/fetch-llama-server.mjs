// Downloads the pinned llama.cpp release binary for the CURRENT platform, verifies SHA-256 and
// unpacks the server into resources/llama/<platform>-<arch>/. Run once before dev/build.
import { createHash } from "node:crypto";
import { execFileSync } from "node:child_process";
import { cpSync, existsSync, mkdirSync, readdirSync, readFileSync, rmSync, statSync, writeFileSync } from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";

const TAG = "b12359"; // same commit as llama.cpp v1.0.0 (b1b770d), the version used for GGUF export/eval
const ASSETS = {
  "win32-x64": { name: `llama-${TAG}-bin-win-cpu-x64.zip`, sha256: "837c1655e87df3b66989f4be33a792a1399c785bf259038dc75c900096683e69" },
  "darwin-arm64": { name: `llama-${TAG}-bin-macos-arm64.tar.gz`, sha256: "82b00abc740160e1b9980e6cc79c117345fa34af058c80e6c0a69aa8ddccde75" },
  "darwin-x64": { name: `llama-${TAG}-bin-macos-x64.tar.gz`, sha256: "25320d529077ef5a3d16e7b5da26438f221d88c8c0930a32b0c79457f5eede56" }
};

const root = path.resolve(path.dirname(fileURLToPath(import.meta.url)), "..");
const key = process.argv[2] ?? `${process.platform}-${process.arch}`;
const asset = ASSETS[key];
if (!asset) {
  console.error(`No pinned llama.cpp asset for ${key}. Supported: ${Object.keys(ASSETS).join(", ")}`);
  process.exit(2);
}
const exe = key.startsWith("win32") ? "llama-server.exe" : "llama-server";
const dest = path.join(root, "resources", "llama", key);
if (existsSync(path.join(dest, exe)) && existsSync(path.join(dest, "llama-server.sha256.json"))) {
  console.log(`already present: ${dest}`);
  process.exit(0);
}

const tmp = path.join(root, ".cache", "llama");
mkdirSync(tmp, { recursive: true });
const archive = path.join(tmp, asset.name);
if (!existsSync(archive)) {
  const url = `https://github.com/ggml-org/llama.cpp/releases/download/${TAG}/${asset.name}`;
  console.log("downloading", url);
  const res = await fetch(url, { redirect: "follow" });
  if (!res.ok) throw new Error(`download failed: HTTP ${res.status}`);
  writeFileSync(archive, Buffer.from(await res.arrayBuffer()));
}
const sha = createHash("sha256").update(readFileSync(archive)).digest("hex");
if (sha !== asset.sha256) {
  rmSync(archive);
  throw new Error(`SHA-256 mismatch for ${asset.name}: expected ${asset.sha256}, got ${sha}`);
}
console.log("sha256 verified", sha);

const unpack = path.join(tmp, `unpack-${key}`);
rmSync(unpack, { recursive: true, force: true });
mkdirSync(unpack, { recursive: true });
// Relative paths + cwd: GNU tar (Git Bash) mistakes "C:" for a remote host; bsdtar reads zip on Windows 10+.
const tarBin = process.platform === "win32" ? path.join(process.env.SystemRoot ?? "C:\\Windows", "System32", "tar.exe") : "tar";
execFileSync(tarBin, ["-xf", path.basename(archive), "-C", path.basename(unpack)], { stdio: "inherit", cwd: tmp });

function find(dir) {
  for (const e of readdirSync(dir)) {
    const p = path.join(dir, e);
    if (statSync(p).isDirectory()) { const r = find(p); if (r) return r; }
    else if (e === exe) return dir;
  }
  return null;
}
const srcDir = find(unpack);
if (!srcDir) throw new Error(`${exe} not found inside ${asset.name}`);
rmSync(dest, { recursive: true, force: true });
mkdirSync(dest, { recursive: true });
cpSync(srcDir, dest, { recursive: true });
writeFileSync(path.join(dest, "llama-server.sha256.json"), JSON.stringify({ tag: TAG, asset: asset.name, sha256: sha }, null, 2));
console.log("installed", dest);
