# GeneLens-Qwen Desktop Architecture (Workstream F)

Research date: 2026-11-26. Dev box: Windows 11 Pro, Node v24.13.0, npm 11.6.2.
Method: versions from `npm view <pkg> version` (read-only); option names read from the typings/source of `app-builder-lib@26.18.0` (the package behind electron-builder); platform behaviour from official docs. Items marked **[VERIFY]** could not be confirmed from an official source in this session and must be spiked before being relied on.

---

## 1. Versions to pin

| Package | Pin (npm latest on 2026-11-26) | Notes |
|---|---|---|
| electron | **45.5.0** (released 2026-11-24) | Chromium 156.0.8078.109, Node **24.22.3**, V8 15.6, **NODE_MODULE_VERSION / ABI 150** (from https://releases.electronjs.org/releases.json). Engine: Node >=22.12 to install. Electron supports the latest 3 stable majors (45, 44, 43) - https://www.electronjs.org/docs/latest/tutorial/electron-timelines |
| electron-builder | **26.18.0** | Same version for app-builder-lib / dmg-builder. |
| electron-vite | **6.0.0** | peer `vite ^6 \|\| ^7 \|\| ^8`; engines Node `^20.19.0 \|\| >=22.12.0`; depends on rolldown (so Vite-8/rolldown based). Official docs I could read only cover v5 (https://electron-vite.org/guide/migration) - v6 changes **[VERIFY]**. |
| vite | **8.3.8** | Node `^20.19 \|\| >=22.12`. |
| @vitejs/plugin-react | **6.3.0** | peer `vite ^8`. Must match Vite 8. |
| react / react-dom | **19.3.1** | |
| typescript | **7.0.2** (npm `latest`) | Fallback if a lint/type tool does not yet support TS 7: `typescript@6.0.3`. Use TS only for `tsc --noEmit`; bundlers transpile. |
| @types/node | **^24** (do NOT take 26.6.10) | Match Electron's bundled Node 24 (Electron itself depends on `@types/node ^24.9.0`). |
| vitest | **5.1.2** | engines Node `^22.12 \|\| ^24 \|\| >=26`; peer vite `^6.4 \|\| ^7 \|\| ^8`. `extends` of root options in projects is on by default since 5.0 (https://vitest.dev/guide/projects). |
| @playwright/test | **1.65.1** | Node >=20. Electron support is "experimental", Electron v21+ (https://playwright.dev/docs/api/class-electron). |
| zod | **4.6.7** | `import { z } from 'zod'`. |
| tailwindcss + @tailwindcss/vite | **4.3.5** | |
| lucide-react | 1.80.0 | |
| @radix-ui/react-dialog | 1.3.1 (example of a Radix primitive; install per-primitive) | |
| @fontsource-variable/inter / manrope | 5.3.0 / 5.3.0 | Bundled fonts (offline). |
| node-llama-cpp | **3.22.4** (ESM-only, `type: module`) | Prebuilt binaries via optionalDependencies `@node-llama-cpp/{mac-arm64-metal, mac-x64, win-x64, win-x64-cuda, win-x64-vulkan, ...}`. |
| @electron/fuses / @electron/notarize / @electron/osx-sign | 2.1.3 / 3.1.2 / 2.7.2 | Pulled in by electron-builder; pin only if you call them directly. |
| electron-updater | 6.8.11 | Optional; this app is offline-first so leave out of v1. |
| GitHub Actions (latest release tags per `gh api`) | checkout v7.0.1, setup-node v7.1.0, upload-artifact v7.0.2, cache v6.1.0 | Pin to the major (`@v7`) or a SHA. |

**Node/ABI requirements**
- Build/dev tooling on Node 24 LTS (matches Electron 45's Node 24.22.3; dev box has 24.13.0, which satisfies every engines field above). CI: `node-version: 24`.
- Electron 45 ABI = **150**. Do not use `node-gyp rebuild` against system Node. If a true Node addon is ever added, rebuild with `@electron/rebuild` (4.2.1) or electron-builder `npmRebuild`; node-llama-cpp ships its own prebuilt llama.cpp binaries (loaded by `dlopen`/N-API), so `npmRebuild: false` is reasonable.
- node-llama-cpp can only run in the **main process** (using it in a renderer "will crash the application"), cannot be cross-packaged (x64 binaries on an arm64 host are not supported; arm64-on-x64 works), and native binaries must not live inside the asar (https://node-llama-cpp.withcat.ai/guide/electron). Consequence for CI: **build each target on its native runner**.
- Because node-llama-cpp is ESM-only, make the main process ESM (Electron >=28 supports ESM main: https://www.electronjs.org/docs/latest/tutorial/esm) or use dynamic `import()`.

---

## 2. Project structure and secure architecture

### 2.1 Layout (electron-vite)

```
genelens-qwen/
  package.json              # "type": "module", "main": "./out/main/index.js"
  electron.vite.config.ts
  electron-builder.yml
  build/                    # icons, entitlements.mac.plist, notarization notes (no secrets)
  resources/                # model-manifest.json (name, url, size, sha256), sample FASTA
  src/
    shared/                 # NO electron/node imports. Imported by all three.
      ipc-contract.ts       # channel names + zod schemas (single source of truth)
      domain/               # pure types: Sequence, Prediction, ModelInfo
    main/
      index.ts              # app lifecycle, smoke-test branch, hardening
      security.ts           # CSP, navigation, permission, request blocking
      protocol.ts           # app:// scheme
      ipc/                  # register.ts (typed handler wrapper), handlers/*.ts
      inference/            # engine.ts interface, llamaEngine.ts, fakeEngine.ts (test only)
      fasta/                # streaming parser (worker / utilityProcess)
      models/               # manifest, downloader, sha256 verify, store
      smoke.ts              # --smoke-test runner
    preload/
      index.ts              # contextBridge: ONLY named, typed functions
    renderer/
      index.html
      src/ (React, Tailwind v4, Radix, lucide)
  tests/ unit/ e2e/ fixtures/
```

electron-vite facts (https://electron-vite.org/guide/ , /guide/dev): one config with `main`, `preload`, `renderer` keys; default `outDir` is `out`; `package.json#main` -> `./out/main/index.js`; in v5+ dependency externalization is on by default (`externalizeDepsPlugin` deprecated, use `build.externalizeDeps`); nested config fields must be static objects. Since Vite 8 is rolldown-based the option may be `build.rolldownOptions` rather than `rollupOptions` **[VERIFY against electron-vite 6 docs]**.

**Gotcha to spike first (sandboxed preload vs ESM).** With `"type": "module"` the toolchain may emit the preload as ESM (`.mjs`). Official doc: sandboxed preloads cannot use ESM imports; they only get a restricted `require` (only `electron` -> `contextBridge, ipcRenderer, webFrame, webUtils, ...`, no Node built-ins) and external modules must be bundled (https://www.electronjs.org/docs/latest/tutorial/sandbox , /esm). So force the preload bundle to **CJS (`index.cjs`) with all deps (zod, shared contract) inlined**, and keep `sandbox: true`. Do not disable sandbox to make ESM work.

### 2.2 BrowserWindow baseline

```ts
new BrowserWindow({
  show: false,
  webPreferences: {
    preload: join(import.meta.dirname, '../preload/index.cjs'),
    contextIsolation: true,   // default since Electron 12
    sandbox: true,            // default since Electron 20
    nodeIntegration: false,
    webSecurity: true,
    allowRunningInsecureContent: false,
    spellcheck: false,
    devTools: !app.isPackaged,
  },
});
```

Checklist source: https://www.electronjs.org/docs/latest/tutorial/security (20 items). Implement all of: only load secure content; no Node integration; context isolation; sandbox; permission handler; keep `webSecurity`; CSP; no insecure content; no experimental features / `enableBlinkFeatures`; no `<webview>`; limit navigation; limit new windows; no `shell.openExternal` with untrusted content; current Electron; **validate IPC sender**; avoid `file://` (use a custom protocol); fuses; do not expose Electron APIs.

### 2.3 Load the UI from a custom `app://` protocol, not `file://`

```ts
// before app ready (can be called once)
protocol.registerSchemesAsPrivileged([
  { scheme: 'app', privileges: { standard: true, secure: true, supportFetchAPI: true } },
]);
app.whenReady().then(() => {
  protocol.handle('app', (req) => {
    const rel = decodeURIComponent(new URL(req.url).pathname);
    const abs = path.normalize(path.join(rendererRoot, rel));
    if (!abs.startsWith(rendererRoot + path.sep)) return new Response('forbidden', { status: 403 }); // path traversal
    return net.fetch(pathToFileURL(abs).toString());
  });
});
```
(API per https://www.electronjs.org/docs/latest/api/protocol.) Dev mode loads the Vite dev server URL; production loads `app://index.html`. Then the fuse `grantFileProtocolExtraPrivileges` can be turned off.

### 2.4 Hardening handlers (all in `main/security.ts`)

```ts
const CSP = [
  "default-src 'none'",
  "script-src 'self'",
  "style-src 'self' 'unsafe-inline'",   // drop 'unsafe-inline' once Tailwind output is the only CSS
  "img-src 'self' data:",
  "font-src 'self'",
  "connect-src 'none'",                 // renderer cannot fetch/XHR/WebSocket anywhere
  "object-src 'none'", "base-uri 'none'", "form-action 'none'", "frame-ancestors 'none'",
].join('; ');
// (dev adds the Vite origin + ws: only when !app.isPackaged)

session.defaultSession.webRequest.onHeadersReceived((d, cb) =>
  cb({ responseHeaders: { ...d.responseHeaders, 'Content-Security-Policy': [CSP] } }));

app.on('web-contents-created', (_e, contents) => {
  contents.on('will-navigate', (e, url) => { if (new URL(url).protocol !== 'app:') e.preventDefault(); });
  contents.on('will-attach-webview', (e) => e.preventDefault());
  contents.setWindowOpenHandler(() => ({ action: 'deny' }));   // open external links only via an allowlisted main-process IPC
});

session.defaultSession.setPermissionRequestHandler((_wc, _perm, cb) => cb(false));
session.defaultSession.setPermissionCheckHandler(() => false);
```
Patterns from the official checklist (CSP via `onHeadersReceived`, `will-navigate`, `setWindowOpenHandler`, `setPermissionRequestHandler`, `will-attach-webview`); `setPermissionCheckHandler` is also an Electron session API - add a unit test for it. Only the *last* `webRequest` listener per event is active, so keep a single `onBeforeRequest` and a single `onHeadersReceived` (https://www.electronjs.org/docs/latest/api/web-request).

### 2.5 Forbidding network from the renderer (defense in depth)

1. **CSP** `connect-src 'none'`, `default-src 'none'` (above).
2. **Request allowlist** in main: one `session.defaultSession.webRequest.onBeforeRequest` that cancels every URL whose scheme is not `app:` (plus `devtools:`/dev-server only when unpackaged): `callback({ cancel: true })` (API documented at the web-request page).
3. **Chromium level** (set before `app.whenReady()`): `app.commandLine.appendSwitch('host-resolver-rules', 'MAP * ~NOTFOUND')` and `app.commandLine.appendSwitch('no-proxy-server')`. `--host-resolver-rules` and `--no-proxy-server` are documented Electron CLI switches (https://www.electronjs.org/docs/latest/api/command-line-switches); the exact `~NOTFOUND` syntax is Chromium's and the Electron page only shows `MAP * 127.0.0.1`-style examples **[VERIFY with a unit/e2e test that `fetch('https://example.com')` from the renderer fails]**. Caution: this also blocks the main-process `net.fetch` used by the model downloader, so either apply it only to the renderer's session (partition) + `setProxy`/webRequest, or enable the downloader only through an explicit, user-triggered code path that uses a separate session (`session.fromPartition('model-download')`) whose rules allow only the pinned model host.
4. **No remote content at all**: no CDN scripts/fonts/images (fonts via `@fontsource-variable/*`, icons via `lucide-react` bundled), no `<webview>`, no analytics. An e2e test asserts zero non-`app://` requests (Playwright `page.on('request')`).
5. **Fuses** (section 3.4).

### 2.6 Typed, zod-validated IPC contract

Principles from https://www.electronjs.org/docs/latest/tutorial/ipc : prefer `ipcRenderer.invoke` / `ipcMain.handle`; never expose `ipcRenderer` or generic `send/on`; wrap listeners so the `event` (which leaks `ipcRenderer` via `event.sender`) never reaches the page; avoid `sendSync`.

`src/shared/ipc-contract.ts`
```ts
import { z } from 'zod';

export const ipc = {
  'model:status':   { in: z.object({}).strict(),
                      out: z.object({ state: z.enum(['missing','downloading','verifying','ready','corrupt']),
                                      sizeBytes: z.number().int().nonnegative(), sha256: z.string().length(64) }) },
  'model:download': { in: z.object({ confirm: z.literal(true) }).strict(), out: z.object({ jobId: z.string().uuid() }) },
  'fasta:open':     { in: z.object({}).strict(),                       // main opens the dialog, renderer never sees a path
                      out: z.object({ fileToken: z.string().uuid(), name: z.string().max(255), bytes: z.number().int() }).nullable() },
  'fasta:analyze':  { in: z.object({ fileToken: z.string().uuid(), recordIndex: z.number().int().min(0) }).strict(),
                      out: z.object({ jobId: z.string().uuid() }) },
  'job:cancel':     { in: z.object({ jobId: z.string().uuid() }).strict(), out: z.object({ cancelled: z.boolean() }) },
} as const;
export type Channel = keyof typeof ipc;
export const events = {   // main -> renderer, one multiplexed channel
  'job:event': z.discriminatedUnion('type', [
    z.object({ type: z.literal('progress'), jobId: z.string().uuid(), pct: z.number().min(0).max(100) }),
    z.object({ type: z.literal('token'),    jobId: z.string().uuid(), text: z.string().max(4096) }),
    z.object({ type: z.literal('done'),     jobId: z.string().uuid(), result: PredictionSchema }),
    z.object({ type: z.literal('error'),    jobId: z.string().uuid(), code: z.string(), message: z.string().max(2000) }),
  ]),
} as const;
```

Main wrapper (the only place `ipcMain.handle` is called):
```ts
export function handle<C extends Channel>(ch: C, fn: (a: z.infer<typeof ipc[C]['in']>, ctx: Ctx) => Promise<z.infer<typeof ipc[C]['out']>>) {
  ipcMain.handle(ch, async (e, raw) => {
    if (!isTrustedFrame(e.senderFrame)) throw new Error('untrusted sender');   // origin === app://..., top frame, our window id
    const args = ipc[ch].in.parse(raw);               // reject malformed input
    const out  = await fn(args, { win: BrowserWindow.fromWebContents(e.sender)! });
    return ipc[ch].out.parse(out);                    // never leak unexpected fields
  });
}
```
Errors thrown in `handle` reach the renderer as only the `message`; convert domain errors to a typed `{ok:false, code}` union instead of throwing. Preload exposes **named functions generated from the contract**, e.g. `window.genelens.model.status()`, `.onJobEvent(cb)` (wrapping `ipcRenderer.on` and returning an unsubscribe), with `export type GeneLensApi` consumed by the renderer's `global.d.ts`. Sender validation per checklist item 17 (`e.senderFrame` origin check).

Streaming tokens: `webContents.send('job:event', evt)` from main; backpressure by batching to ~30-60 Hz. Cancellation via `job:cancel` -> `AbortController` passed to the inference call.

### 2.7 Large files / FASTA via main only

- Renderer never reads files. `fasta:open` calls `dialog.showOpenDialog` in main, `realpath`s the result, checks `isFile()`, extension allowlist (`.fa .fasta .fna .faa .txt .gz`), and a configurable size cap, then stores `Map<fileToken, {path,size,mtime}>` and returns an opaque token. Drag-and-drop: the sandboxed preload can use `webUtils.getPathForFile(file)` (available in the sandboxed `electron` subset) and forward the path to main for the same validation; never trust a renderer-supplied path directly.
- Parse as a stream (`fs.createReadStream` + line splitter, `zlib.createGunzip` for `.gz`) inside a `utilityProcess`/worker so the main event loop and UI stay responsive. Build only an index (record offsets, ids, lengths) in memory; fetch a record's sequence window on demand. Enforce limits: max record length, max records, IUPAC alphabet check (`/^[ACGTUNRYKMSWBDHVacgtunrykmswbdhv\-*]+$/` for nucleotide), reject binary data.
- Send the renderer only summaries/windows (e.g. <= a few hundred KB per IPC message, zod `max()` limits). Large payloads (e.g. full result tables) via paged `invoke` calls or a `MessagePort` (https://www.electronjs.org/docs/latest/tutorial/message-ports).
- Inference runs in a `utilityProcess` (preferred; crash isolation, can be killed on cancel) or in-process async if node-llama-cpp's own native threading is sufficient - spike both; the library requirement is only "not in the renderer".

---

## 3. electron-builder configuration

### 3.1 `electron-builder.yml` (no secrets; all credentials come from env)

```yaml
appId: org.genelens.qwen            # also drives the NSIS GUID - never change after first release
productName: GeneLens-Qwen
copyright: Copyright (c) 2026 GeneLens
directories: { buildResources: build, output: release }
files:
  - out/**
  - package.json
  - "!**/*.map"
  - "!node_modules/@node-llama-cpp/win-x64-cuda*/**"   # keep installer small; see 3.5
  - "!node_modules/@node-llama-cpp/linux-*/**"
asar: true
asarUnpack:
  - "**/node_modules/node-llama-cpp/**/*.node"
  - "**/node_modules/@node-llama-cpp/**"      # prebuilt llama.cpp .node/.dll/.dylib/.so
  - "**/*.{node,dll,dylib,so}"
npmRebuild: false                              # prebuilt binaries, no Electron-ABI addon to compile
electronLanguages: [en-US]
compression: normal
extraResources:
  - { from: resources/model-manifest.json, to: model-manifest.json }
  # Optional "offline bundle" flavour only: { from: resources/model/qwen.gguf, to: model/qwen.gguf }  (see 3.5)
electronFuses:                                  # applied by electron-builder via @electron/fuses
  runAsNode: false
  enableCookieEncryption: true
  enableNodeOptionsEnvironmentVariable: false
  enableNodeCliInspectArguments: false          # set true ONLY for the Playwright e2e build
  enableEmbeddedAsarIntegrityValidation: true
  onlyLoadAppFromAsar: true
  grantFileProtocolExtraPrivileges: false
win:
  target: [{ target: nsis, arch: [x64] }]
  artifactName: ${productName}-${version}-win-x64-setup.${ext}
  # signing: see 3.3 (azureSignOptions / CSC_LINK); leave unset for unsigned CI builds
nsis:
  oneClick: false
  perMachine: false                  # per-user install: no admin, installs to %LOCALAPPDATA%\Programs
  allowToChangeInstallationDirectory: true
  allowElevation: true               # lets user pick "all users" on the install-mode page
  deleteAppDataOnUninstall: false    # keep downloaded GGUF + user data (only applies to one-click anyway)
  createDesktopShortcut: true
  differentialPackage: false         # offline app, no electron-updater in v1 -> no blockmap overhead
mac:
  target: [{ target: dmg, arch: [arm64] }]       # x64 passed on the CLI by the Intel job (--x64)
  category: public.app-category.healthcare-fitness
  artifactName: ${productName}-${version}-mac-${arch}.${ext}
  hardenedRuntime: true
  gatekeeperAssess: false
  entitlements: build/entitlements.mac.plist
  entitlementsInherit: build/entitlements.mac.plist
  notarize: true                     # active only if APPLE_* env vars below are present
  minimumSystemVersion: "12.0"       # [VERIFY] Electron 45's minimum macOS before fixing this value
dmg:
  title: ${productName} ${version}
  sign: false                        # sign the .app, not the dmg (default)
```

Option names/defaults verified from `app-builder-lib@26.18.0` typings: `oneClick` default true; `perMachine` default false; with `oneClick:false` and `perMachine:false` the installer shows the install-mode (per-user vs per-machine) page; `allowToChangeInstallationDirectory` default false; `allowElevation` default true; `differentialPackage` default true; `hardenedRuntime` default true; `gatekeeperAssess` default false; `mergeASARs`/`x64ArchFiles` only matter for `universal`. We ship **separate arm64 and x64 DMGs** (not universal) because node-llama-cpp's Metal (arm64) and x64 binaries differ and cannot be cross-built.

### 3.2 macOS entitlements (`build/entitlements.mac.plist`)

electron-builder's default template (shipped in `app-builder-lib/templates/entitlements.mac.plist`) contains exactly:
```xml
<key>com.apple.security.cs.allow-jit</key><true/>
<key>com.apple.security.cs.allow-unsigned-executable-memory</key><true/>
<key>com.apple.security.cs.disable-library-validation</key><true/>
```
- `allow-jit`: required by V8 (the builder docs warn arm64 + Electron 20+ crashes without it).
- `allow-unsigned-executable-memory`: part of the default Electron template.
- `disable-library-validation`: lets the hardened app `dlopen` the unpacked llama.cpp/N-API `.node`/`.dylib` files even if their signing identity differs; also **required for ad-hoc signed CI builds** with hardened runtime (builder typings say so explicitly).
- Metal GPU inference needs no additional entitlement as far as I know **[VERIFY on a notarized arm64 build: load a model with `gpu: 'metal'` and confirm]**. No network-client entitlement is needed (not sandboxed/MAS). Do not add camera/mic/etc.
- Unsigned CI builds: electron-builder 26.x no longer falls back to ad-hoc signing ("signing is skipped ... no automatic ad-hoc fallback"). arm64 binaries need at least an ad-hoc signature to launch on Apple Silicon, so for the unsigned CI artifact set `mac.identity: "-"` (CLI: `-c.mac.identity=-`) **with** the entitlements above; users then need right-click -> Open / `xattr -cr`. Setting `identity: null` (or `CSC_IDENTITY_AUTO_DISCOVERY=false`) skips signing entirely and the arm64 app may not launch.

### 3.3 Signing / notarization via env vars (nothing in the repo)

| Platform | Mechanism | Env vars (GitHub Actions secrets) |
|---|---|---|
| macOS sign | Developer ID Application cert | `CSC_LINK` (base64 `.p12`, path or URL), `CSC_KEY_PASSWORD`; optional `CSC_NAME` |
| macOS notarize (preferred) | App Store Connect API key | `APPLE_API_KEY` (path to `.p8` - write it from a secret to `$RUNNER_TEMP`), `APPLE_API_KEY_ID`, `APPLE_API_ISSUER` |
| macOS notarize (alternative) | Apple ID | `APPLE_ID`, `APPLE_APP_SPECIFIC_PASSWORD`, `APPLE_TEAM_ID` |
| macOS notarize (local) | keychain profile | `APPLE_KEYCHAIN`, `APPLE_KEYCHAIN_PROFILE` |
| Windows - Azure Trusted Signing (now "Azure Artifact Signing") | `win.azureSignOptions` | `AZURE_TENANT_ID`, `AZURE_CLIENT_ID`, `AZURE_CLIENT_SECRET` (Entra `EnvironmentCredential`) |
| Windows - certificate/cloud HSM | `win.signtoolOptions` or `CSC_LINK`/`CSC_KEY_PASSWORD` (`WIN_CSC_LINK`) | per vendor (e.g. DigiCert KeyLocker via custom `win.sign` script) |

Sources: notarize env list from the `mac.notarize` doc comment in `macOptions.d.ts` (26.18.0; API-key route recommended over Apple ID, see electron-builder issue #7859); Azure fields from `WindowsAzureSigningConfiguration` (`publisherName`, `endpoint`, `certificateProfileName`, `codeSigningAccountName`; electron-builder installs the PowerShell `TrustedSigning` module >=0.5.0 at build time); Electron's overview https://www.electronjs.org/docs/latest/tutorial/code-signing (Azure signing is the cheapest Windows option and avoids SmartScreen warnings but is country-limited; since June 2023 Microsoft requires EV certificates whose keys sit on FIPS-140-L2 hardware, so cloud signing is the practical CI route).

Config for the signed path (public, non-secret values only), applied as an overlay file `electron-builder.signed.yml` used when secrets exist:
```yaml
forceCodeSigning: true
win:
  azureSignOptions:
    publisherName: "CN=Your Publisher"          # must equal cert subject
    endpoint: https://eus.codesigning.azure.net  # your region's endpoint
    certificateProfileName: genelens-profile
    codeSigningAccountName: genelens-signing
```
`forceCodeSigning: true` in the signed overlay makes a missing credential fail the release build instead of silently shipping unsigned. Do not commit `.p12`, `.p8`, passwords, or tenant secrets; in CI decode them to `$RUNNER_TEMP` and delete after. Note `CSC_FOR_PULL_REQUEST` - electron-builder skips signing on PR builds unless this is `true`; leave it unset (signing on forks would expose secrets).

### 3.4 Fuses (security + test interplay)
Documented fuses and defaults: https://www.electronjs.org/docs/latest/tutorial/fuses . Recommended above: disable `runAsNode`, `nodeOptions`, `nodeCliInspect`, and `grantFileProtocolExtraPrivileges`; enable `embeddedAsarIntegrityValidation` + `onlyLoadAppFromAsar` (macOS since Electron 16, Windows since 30) and `cookieEncryption` (one-way). **Playwright needs `nodeCliInspect` enabled** (its Electron class docs say a launch timeout may mean the fuse is false), so the e2e build uses a config overlay with `enableNodeCliInspectArguments: true` or runs against the unpacked `out/` via `electron .`; the shipped artifacts keep it off. Smoke-test in CI uses an app argument, not the inspector, so it works on the hardened build.

### 3.5 Bundling the GGUF vs download-with-SHA256

Constraints: NSIS installers are limited to 2 GiB *after compression* (NSIS bug tracker/wiki; Windows .exe limit 4 GiB; fork NSISBI lifts it and can be plugged in via `customNsisBinary`). electron-builder's NSIS packs `extraResources` into the same compressed archive. GitHub release assets and Actions artifacts also have per-file limits (2 GiB for releases is my recollection **[VERIFY]**). DMG has no such limit but notarization must upload everything. GGUF is already incompressible; compressing wastes build time.

Recommendation: **ship a small installer + first-run model manager** (default), and offer an optional "offline bundle" for macOS (and for Windows only if the model is comfortably under ~1.5 GB).

Download flow (main process only, user-initiated, `model:download` requires `{confirm:true}`):
1. Compiled-in `resources/model-manifest.json` (protected by the asar integrity fuse): `{ id, filename, url, sizeBytes, sha256, license }`. The expected hash is never fetched from the network.
2. Host allowlist (only the pinned HTTPS host and its documented CDN redirects, re-checked after each redirect); HTTPS only; reject HTTP redirects.
3. Download to `userData/models/<filename>.part` with `Range` resume; do not trust `Content-Length` alone, compare to `sizeBytes` after.
4. Hash incrementally while streaming (`crypto.createHash('sha256')`); when finished compare to manifest with `timingSafeEqual`; on mismatch delete the `.part`, report `corrupt`.
5. `fsync`, then atomic `rename` to final path; store a `.sha256` sidecar plus mtime/size so startup can do a fast re-verify (full re-hash only on demand or if size/mtime changed).
6. Free-disk-space check before starting; progress via `job:event`.
7. **Offline paths**: (a) "Import model file..." (dialog -> same verify), (b) env `GENELENS_MODEL_PATH` (used by CI), (c) optional bundled copy in `process.resourcesPath/model/` verified on first launch then used in place (never copied if >1 GB).
8. The downloader is the only code allowed to touch the network; it is feature-flagged off in the "offline bundle" build (`GENELENS_OFFLINE_ONLY`).

Windows installer size trap: node-llama-cpp's optional deps include `win-x64-cuda`, `win-x64-cuda-ext`, `win-x64-vulkan` which are large. Decide per release: CPU-only (exclude all, smallest), Vulkan (broad GPU support), or CUDA (large, NVIDIA only). Exclude with `files` negations as shown.

---

## 4. GitHub Actions design

### 4.1 Runner labels (verified against https://github.com/actions/runner-images README on 2026-11-26)
| Need | Label | Arch |
|---|---|---|
| Windows x64 | `windows-latest` (= `windows-2025`); also `windows-2022` | x64 |
| macOS arm64 | `macos-15` (or `macos-latest` = `macos-26`, also `macos-26`) | arm64 |
| macOS x64 | `macos-15-intel` (also `macos-26-intel`) | x64 |
| **Do not use** | `macos-14` - "All macOS 14 images retired from GitHub Actions on November 2, 2026" (README; https://github.blog/changelog/2026-10-01-github-actions-macos-14-runner-image-retirement). `macos-13` is gone (https://github.blog/changelog/2025-09-19-github-actions-macos-13-runner-image-is-closing-down). | |

Intel runners: GitHub said it will stop supporting the Intel architecture on macOS when the macOS 15 image retires in fall 2027 (same 2025-09-19 changelog); some third parties cite August 2027 - treat "end of 2027" as the planning horizon for Intel DMGs. Pin `macos-15` rather than `macos-latest` so the SDK/Xcode does not change under you.

### 4.2 Workflow (`.github/workflows/build.yml`)

```yaml
name: build
on:
  push: { branches: [main], tags: ['v*'] }
  pull_request:
  workflow_dispatch:
    inputs: { real_model: { type: boolean, default: false } }
permissions: { contents: read }
concurrency: { group: build-${{ github.ref }}, cancel-in-progress: true }

jobs:
  test:
    runs-on: ubuntu-latest
    steps:
      - uses: actions/checkout@v7
      - uses: actions/setup-node@v7
        with: { node-version: 24, cache: npm }
      - run: npm ci
      - run: npm run typecheck && npm run lint && npm run test:unit -- --coverage

  package:
    needs: test
    strategy:
      fail-fast: false
      matrix:
        include:
          - { os: windows-latest, name: win-x64,   args: "--win nsis --x64" }
          - { os: macos-15,       name: mac-arm64, args: "--mac dmg --arm64" }
          - { os: macos-15-intel, name: mac-x64,   args: "--mac dmg --x64" }
    runs-on: ${{ matrix.os }}
    timeout-minutes: 60
    env:
      ELECTRON_BUILDER_CACHE: ${{ runner.temp }}/eb-cache
    steps:
      - uses: actions/checkout@v7
      - uses: actions/setup-node@v7
        with: { node-version: 24, cache: npm }
      - run: npm ci                     # installs the host-native @node-llama-cpp/* binary
      - run: npm run build              # electron-vite build -> out/
      # Unsigned (default for PRs/forks): ad-hoc on macOS, unsigned on Windows
      - name: Package (unsigned)
        if: ${{ github.ref_type != 'tag' }}
        shell: bash
        env: { CSC_IDENTITY_AUTO_DISCOVERY: "false" }
        run: |
          EXTRA=""; [[ "${{ runner.os }}" == "macOS" ]] && EXTRA="-c.mac.identity=- -c.mac.notarize=false"
          npx electron-builder ${{ matrix.args }} --publish never $EXTRA
      # Signed release (tags only; secrets never reach PRs)
      - name: Package (signed)
        if: ${{ github.ref_type == 'tag' }}
        shell: bash
        env:
          CSC_LINK: ${{ secrets.MAC_CSC_LINK }}            # mac legs only in practice
          CSC_KEY_PASSWORD: ${{ secrets.MAC_CSC_KEY_PASSWORD }}
          APPLE_API_KEY_ID: ${{ secrets.APPLE_API_KEY_ID }}
          APPLE_API_ISSUER: ${{ secrets.APPLE_API_ISSUER }}
          AZURE_TENANT_ID: ${{ secrets.AZURE_TENANT_ID }}
          AZURE_CLIENT_ID: ${{ secrets.AZURE_CLIENT_ID }}
          AZURE_CLIENT_SECRET: ${{ secrets.AZURE_CLIENT_SECRET }}
        run: |
          if [[ "${{ runner.os }}" == "macOS" ]]; then
            echo "${{ secrets.APPLE_API_KEY_P8 }}" > "$RUNNER_TEMP/AuthKey.p8"
            export APPLE_API_KEY="$RUNNER_TEMP/AuthKey.p8"
          fi
          npx electron-builder ${{ matrix.args }} --publish never --config electron-builder.yml --config electron-builder.signed.yml
      - uses: actions/upload-artifact@v7
        with:
          name: genelens-${{ matrix.name }}-${{ github.sha }}
          path: |
            release/*.exe
            release/*.dmg
            release/*.blockmap
            release/*.yml
          if-no-files-found: error
          retention-days: 14
      # Smoke test on the *packaged* unpacked app (see 4.3) - uses cached tiny/real GGUF
      - uses: actions/cache@v6
        with: { path: ${{ runner.temp }}/models, key: gguf-${{ hashFiles('resources/model-manifest.json') }} }
      - name: Smoke test packaged app
        shell: bash
        run: node scripts/ci-smoke.mjs --platform "${{ runner.os }}" --arch "${{ matrix.name }}"
```
(Split Windows/macOS secret handling into separate steps in the real file; the compact form above is illustrative. Multiple `--config` flags and `-c.key=value` overrides must be tested **[VERIFY merge semantics]**. Place the cache step before the smoke step as shown; the upload step should ideally run after the smoke step so only smoke-passing artifacts are published - reorder as preferred.)

Notes: no `xvfb` needed on Windows/macOS runners (they have a desktop session); it would only be required on Linux. Do not run `npm ci` with `--omit=optional` (that removes the native llama binary). Each OS leg must `npm ci` on its own native runner (node-llama-cpp cannot cross-package). Artifacts are unsigned unless the tag path ran; add an `-unsigned` marker to unsigned artifact names so they are never mistaken for releases.

### 4.3 Headless smoke test: `--smoke-test`

Design (in `main/smoke.ts`, run before any window is created; gated by `process.argv.includes('--smoke-test')`, not by env, and refuses to run unless `--smoke-out <file>` is given):

```
GeneLens-Qwen[.exe] --smoke-test --smoke-out result.json [--model <path>] [--timeout-ms 300000] [--gpu none]
```
Steps: (1) `app.disableHardwareAcceleration()`; no BrowserWindow (or hidden) - the goal is the native/inference stack, UI e2e is covered by Playwright; (2) resolve model: `--model` or `GENELENS_MODEL_PATH` or `userData/models`; verify SHA-256 against the manifest; (3) `getLlama({ gpu: false })` on CI (GitHub macOS arm64 VMs and Windows runners have no usable GPU; Metal/Vulkan availability there is **[VERIFY]**); load model; (4) run **one** prediction on a built-in fixture sequence with `temperature: 0`, fixed seed, small `maxTokens`; (5) validate output against the same zod schema used by IPC; (6) write `result.json` (versions, platform, arch, load ms, tokens/s, output hash) and `app.exit(code)` - use `app.exit`, not `app.quit`, so no window/quit handlers interfere. A watchdog `setTimeout` exits with code 13.

Exit codes: 0 ok; 10 model missing/hash mismatch; 11 model load failed (native binary missing/unloadable - the usual packaging bug); 12 inference failed; 13 timeout; 14 output failed schema; 15 unexpected network attempt.

Launch commands in CI (`scripts/ci-smoke.mjs` spawns, waits, prints `result.json`, propagates exit code):
- Windows: `release/win-unpacked/GeneLens-Qwen.exe --smoke-test ...` (GUI-subsystem exe: stdout is not attached to the console, hence the JSON file; use `Start-Process -Wait -PassThru` or Node `spawn` and read the file). Stronger variant: run the real NSIS installer silently (`Setup.exe /S`) and launch the installed exe from `%LOCALAPPDATA%\Programs\...` to test the installer path too.
- macOS: `release/mac-arm64/GeneLens-Qwen.app/Contents/MacOS/GeneLens-Qwen --smoke-test ...` (x64 builds output to `release/mac/`); stronger variant: `hdiutil attach *.dmg`, copy `.app` to `$RUNNER_TEMP`, run. For ad-hoc builds `xattr -cr` the copy to be safe.
- This catches the three classic packaging failures: native binary not unpacked from asar, missing entitlement/library-validation, wrong arch binary.

Model for CI: either a tiny GGUF fixture (a few MB, fetched by sha256) for fast PR smoke, or the real model restored from `actions/cache` (key = manifest hash) on tags/nightly.

---

## 5. Testing strategy

### 5.1 Vitest (unit/integration) - `vitest.config.ts` with projects
```ts
export default defineConfig({
  test: {
    projects: [
      { test: { name: 'shared+main', environment: 'node', include: ['src/shared/**/*.test.ts', 'src/main/**/*.test.ts'] } },
      { plugins: [react()], test: { name: 'renderer', environment: 'jsdom', include: ['src/renderer/**/*.test.tsx'],
          setupFiles: ['tests/setup-renderer.ts'] } },
    ],
    coverage: { provider: 'v8', include: ['src/**'], thresholds: { lines: 80 } },
  },
});
```
(`test.projects` per https://vitest.dev/guide/projects ; the older `workspace` is deprecated since 3.2.) What to test: zod contract schemas (valid/invalid/oversize/prototype-pollution payloads), the `handle()` wrapper with a fake `senderFrame`, FASTA parser (CRLF, empty records, gzip, huge lines, non-IUPAC), SHA-256 downloader against a local `http.createServer` serving a small file (resume, mismatch, redirect-to-other-host rejection), model manifest loader, path-traversal guard in `app://`, `isTrustedFrame`, React components with Testing Library. Mock `electron` with `vi.mock('electron', ...)`; keep Electron-touching code thin and inject dependencies.

### 5.2 Playwright for Electron (UI e2e)
```ts
import { _electron as electron, test, expect } from '@playwright/test';
test('analyzes a FASTA offline', async () => {
  const app = await electron.launch({
    args: ['out/main/index.js', '--user-data-dir=' + tmp],     // unpackaged build with nodeCliInspect on
    env: { ...process.env, GENELENS_ENGINE: 'fake', GENELENS_E2E: '1', GENELENS_TEST_OPEN_FILE: fixture },
  });
  const win = await app.firstWindow();
  const reqs: string[] = []; win.on('request', r => reqs.push(r.url()));
  await win.getByRole('button', { name: /open fasta/i }).click();   // dialog stubbed in main
  await expect(win.getByText(/prediction/i)).toBeVisible();
  expect(reqs.filter(u => !u.startsWith('app://'))).toEqual([]);     // proves no network
  await app.close();
});
```
Facts (https://playwright.dev/docs/api/class-electron): `electron.launch({args, executablePath, env, timeout})`; main-process access via `electronApp.evaluate(({app, dialog}) => ...)` (use it to stub `dialog.showOpenDialog`); Electron v21+; API is experimental; if launch times out check the `nodeCliInspect` fuse. Config: one Playwright `projects` entry per OS in CI matrix (`workers: 1`, `retries: process.env.CI ? 1 : 0`, `trace: 'retain-on-failure'`, screenshots on failure as artifacts). Linux CI would need `xvfb-run`, but Windows/macOS legs do not.

To test the packaged app with Playwright pass `executablePath` and build with the fuse overlay enabling `nodeCliInspect`; otherwise rely on the smoke test for the packaged artifact.

### 5.3 Real-model e2e
- Two engine implementations behind one `InferenceEngine` interface: `FakeEngine` (deterministic canned output; compiled only when `import.meta.env.MODE !== 'production'` or via `define`, so it cannot ship) for fast PR e2e; `LlamaEngine` for real.
- `@real-model` tests: separate Playwright project (`grep: /@real-model/`), run on `workflow_dispatch`, nightly cron, and tags; model fetched once and cached (`actions/cache`, key = manifest sha256), verified by hash before use; `temperature: 0` + fixed seed; assert on **structure and invariants** (valid schema, label in allowed set, latency under budget, deterministic repeat) plus a golden-file comparison with a tolerance policy, not exact token strings (llama.cpp output may differ across CPUs/BLAS/Metal). Keep `gpu: false` on CI for determinism; run a Metal/GPU variant on a self-hosted or local Mac **[VERIFY runner GPU availability]**.
- Same tests run locally on the dev machine with `GENELENS_MODEL_PATH` pointing to the downloaded GGUF.

---

## 6. Building NSIS on this Windows box without admin

**Observed on this machine (2026-11-26):** `whoami /priv` does not list `SeCreateSymbolicLinkPrivilege` for the current (non-elevated) token; the `AppModelUnlock\AllowDevelopmentWithoutDevLicense` (Developer Mode) value is absent/not enabled; `%LOCALAPPDATA%\electron-builder\Cache` does not exist yet. I did not run a build (research was read-only). So the known symlink failure is **expected** here.

**Known issue:** electron-builder downloads `winCodeSign-2.6.0.7z` (hard-coded in `toolsets/windows.js` for the default `toolsets.winCodeSign` of `"0.0.0"`), which contains macOS `.dylib` symlinks (`libcrypto.dylib`, `libssl.dylib`); 7-Zip fails extracting them on Windows without symlink privilege: "Cannot create symbolic link ... A required privilege is not held by the client" (https://github.com/electron-userland/electron-builder/issues/8149, closed 2026-02-09 via PR #9430).

Fixes, in the order I would try (all unverified on this box):
1. **Skip the tool entirely for local/unsigned builds:** `win.signAndEditExecutable: false` (documented in the typings: disables resedit-based resource editing and signing; the exe loses its icon/metadata) or `win.signExecutable: false` to skip only signing, plus `CSC_IDENTITY_AUTO_DISCOVERY=false`. Package with `npx electron-builder --win nsis --x64 -c.win.signAndEditExecutable=false`. NSIS itself comes from a different download (nsis-3.0.4.1 / nsis-resources) with no symlinks.
2. **Opt in to the new toolset:** `toolsets: { winCodeSign: "1.1.0" }` (beta; added in 26.8.0, maintainer says it becomes the default in v27). Caveat from the issue thread: on 26.8.1 some steps (rcedit via `app-builder-bin`) still fetched the legacy archive; the 26.18.0 source still resolves legacy for `null`/`"0.0.0"`, so test it.
3. **Pre-seed the cache:** download `winCodeSign-2.6.0.7z` yourself, extract it ignoring the symlink errors (`7z x -y -o"%LOCALAPPDATA%\electron-builder\Cache\winCodeSign\winCodeSign-2.6.0"`; the Windows-side files extract fine, only darwin symlinks fail), then electron-builder reuses the folder. Most-cited workaround in the issue.
4. **Enable Developer Mode** (Settings -> System -> For developers) which grants the symlink right to standard users (reported inconclusively in the thread) - or run an elevated shell once to populate the cache; later runs read the cache without elevation.
5. **Authoritative Windows artifacts always come from the `windows-latest` CI runner** (runs as admin), so the local box only needs a `--dir` smoke build or option 1.

Other Windows-side notes: the NSIS per-user install (`perMachine:false`, `oneClick:false`) needs no admin to *install*; building needs none either once the cache issue is avoided. Keep the repo path short (long `node_modules` paths + `asarUnpack` can hit MAX_PATH), consider excluding the repo from Defender real-time scan for faster builds, and use `compression: normal` (not `maximum`) given large unpacked native binaries.

---

## 7. Design-token workflow from the reference screenshot

I could not view the screenshot in this session; the values below are **estimates from your description** ("soft mint ~#E6F7EF, emerald ~#1FE3A2, 24px panels"). Replace them by sampling the real image.

### 7.1 Workflow
1. **Sample**: with the reference open in Figma (or any eyedropper), record: page background, card, card border, sidebar bg, primary text, muted text, accent, accent-hover/pressed, accent-soft (chips/selected row), code-card header/tabs/body, input pill, danger/warning/success. Record radii (panel, card, pill, button), shadows (note blur/offset/alpha), spacing rhythm (likely 4/8 grid), type sizes.
2. **Normalize** to OKLCH (perceptually uniform, good for generating hover/dark steps): `oklch(L C H)`; generate a 50-900 mint/emerald scale from the sampled accent.
3. **Put tokens in one place**: `src/renderer/styles/tokens.css` using Tailwind v4's CSS-first `@theme` (https://tailwindcss.com/docs/theme): variables in `--color-*`, `--font-*`, `--radius-*`, `--shadow-*` namespaces automatically become utilities (`bg-surface`, `rounded-panel`, `shadow-card`). Plain non-utility vars go in `:root`. Use `@theme inline` when a theme var references another var (e.g. `--font-sans: var(--font-inter)`).
4. **Optional**: export the same token set to Figma Variables (Figma MCP `get_variable_defs`) or a `tokens.json` (Style Dictionary) so design and code do not drift; check in a `docs/design-tokens.md`.
5. **Verify visually**: Playwright screenshot of a "kitchen-sink" route compared to the reference (`toHaveScreenshot` with a generous threshold) and an automated contrast check (WCAG AA 4.5:1 body, 3:1 large/UI). Note: emerald `#1FE3A2` on white is only about 1.7:1 contrast (my calculation) - never use it for text; use a darker emerald (about `#0B7A57`) for text/icons on light surfaces and dark text (`#0B1F18`) on bright-emerald buttons.

### 7.2 Starting tokens (estimates; adjust after sampling)
```css
@import "tailwindcss";
@theme {
  --color-mint-50:  #F3FBF7;  --color-mint-100: #E6F7EF;   /* app background */
  --color-mint-200: #CDEFE0;  --color-mint-300: #A9E5CB;
  --color-emerald-400: #1FE3A2;  /* accent (reference) */
  --color-emerald-500: #14C98C;  --color-emerald-600: #0B9F70;  --color-emerald-700: #0B7A57;  /* text-on-light accent */
  --color-ink-900: #0B1F18;  --color-ink-600: #3F5A4F;  --color-ink-400: #7C948A;   /* text, muted, placeholder */
  --color-surface: #FFFFFF;  --color-surface-muted: #F6FBF8;  --color-line: #E1EEE7;
  --color-code-bg: #0F1F19;  --color-code-fg: #D8F5E8;
  --color-danger: #E5484D;   --color-warning: #F5A524;

  --radius-pill: 9999px;  --radius-panel: 24px;  --radius-card: 20px;  --radius-control: 14px;
  --shadow-card: 0 1px 2px rgb(16 60 40 / 0.04), 0 8px 24px -8px rgb(16 60 40 / 0.10);
  --shadow-float: 0 12px 40px -12px rgb(16 60 40 / 0.18);

  --font-sans: "Inter Variable", ui-sans-serif, system-ui, sans-serif;
  --font-mono: "JetBrains Mono Variable", ui-monospace, SFMono-Regular, Menlo, Consolas, monospace;
}
```
Dark mode (optional): redefine surfaces under `[data-theme="dark"]` (deep green-black `#0B1511`, cards `#12201A`); keep the accent.

### 7.3 Component and library stack
- **Tailwind CSS v4.3.5** via `@tailwindcss/vite` (CSS-first config; no `tailwind.config.js`).
- **Radix UI primitives** (unstyled, accessible): Dialog, DropdownMenu (sidebar "menu"), Tabs (code-card tabs), Tooltip, ScrollArea, Select, Switch, Progress, ToggleGroup (pill nav). Install only the primitives used (`@radix-ui/react-dialog` 1.3.1 etc.).
- **shadcn/ui-style local components** (copy-in, owned by the repo, styled with the tokens above) rather than a heavy runtime kit; **class-variance-authority + tailwind-merge + clsx** for variants.
- **lucide-react** icons (tree-shakable SVG, bundled - no network).
- **Layout mapping**: left sidebar (New Chat button in `bg-emerald-400 text-ink-900 rounded-pill`, menu list, history with `ScrollArea`); top pill nav = Radix `ToggleGroup`/`Tabs` styled `rounded-pill bg-surface shadow-card`; main white `rounded-panel` cards on `bg-mint-100`; code card = dark `--color-code-bg` panel with Radix Tabs header and copy button (use `shiki` or `highlight.js` bundled locally for FASTA/JSON highlighting, no CDN); bottom input = sticky `rounded-pill` field with send button.
- **Virtualization** for long chat/history/sequence lists: `@tanstack/react-virtual`. **State**: Zustand or React context + `useSyncExternalStore` over the typed preload API; avoid Redux.
- **Motion**: CSS transitions first; `motion` only if needed. Respect `prefers-reduced-motion`.
- **Fonts**: **Inter Variable** (`@fontsource-variable/inter` 5.3.0) is the safest match for this soft, rounded-but-neutral AI-chat look and has excellent number/tabular support for genomic data; **Manrope** (`@fontsource-variable/manrope` 5.3.0) is the more geometric/friendly alternative if the reference headline type is rounder; **Geist** (`geist` 1.9.2) is the Vercel-style option. Pair with a monospace for sequences/code (JetBrains Mono, Geist Mono). Self-host via fontsource imports in the renderer entry - required because CSP is `font-src 'self'` and the app must work offline. These families are commonly distributed under the SIL OFL; confirm each package's LICENSE before shipping **[VERIFY]**.
- **Accessibility**: Radix gives focus management/ARIA; add visible focus rings, minimum 44px hit targets for pill controls, and the contrast rules from 7.1.

---

## Open items to spike first (ordered by risk)
1. electron-vite 6: emit **CJS sandboxed preload** while main is ESM; confirm option names (`rolldownOptions` vs `rollupOptions`).
2. node-llama-cpp inside a packaged app on all three legs: `asarUnpack` globs, ESM main, `gpu:false` on CI, Metal on a real arm64 Mac; decide utilityProcess vs in-main.
3. macOS notarization with unpacked `.node`/`.dylib` and `disable-library-validation`.
4. Windows local build path (option 1 or 3 in section 6) so the dev box can iterate.
5. Network-blocking test (`host-resolver-rules ... ~NOTFOUND`) coexisting with the user-triggered model downloader.
6. Installer size policy for the GGUF (NSIS 2 GiB compressed cap; choose download-by-default).

## Sources
- Electron security checklist: https://www.electronjs.org/docs/latest/tutorial/security
- Electron IPC: https://www.electronjs.org/docs/latest/tutorial/ipc ; sandbox: .../tutorial/sandbox ; ESM: .../tutorial/esm ; fuses: .../tutorial/fuses ; code signing: .../tutorial/code-signing ; timelines: .../tutorial/electron-timelines ; protocol: .../api/protocol ; webRequest: .../api/web-request ; CLI switches: .../api/command-line-switches
- Electron release data: https://releases.electronjs.org/releases.json
- electron-builder (typings/source of app-builder-lib 26.18.0; docs site https://www.electron.build is JS-rendered and could not be fetched); issue https://github.com/electron-userland/electron-builder/issues/8149
- electron-vite: https://electron-vite.org/guide/ , /guide/dev , /guide/migration
- node-llama-cpp Electron guide: https://node-llama-cpp.withcat.ai/guide/electron
- Playwright Electron: https://playwright.dev/docs/api/class-electron
- Vitest projects: https://vitest.dev/guide/projects
- Tailwind v4 theme: https://tailwindcss.com/docs/theme
- GitHub runner images: https://github.com/actions/runner-images ; https://github.blog/changelog/2025-09-19-github-actions-macos-13-runner-image-is-closing-down ; https://github.blog/changelog/2026-10-01-github-actions-macos-14-runner-image-retirement
- NSIS size limits: https://nsis.sourceforge.io/Failure_when_compiling_a_big_installer
