# Telemetry

LTX Desktop sends a small amount of anonymous usage data so the team can see how the app is used and where it fails. That is the only purpose. The data is used to improve the app: which features people reach for, which settings they pick, and which generations fail or get cancelled. It is not used for advertising, it is not sold, and it is not linked to an account, a name, or an email address.

No personal information, generated content, prompts, negative prompts, file paths, custom LoRA file names, or IP-derived location is collected.

A random installation ID is created on the first event and stored on the device. It lets us tell that several events came from the same install. It is not an account, and it cannot be used to identify a person.

## What is collected

Every event includes the app version, a device timestamp, the installation ID, and the platform (macOS, Windows, or Linux).

**App launch** (`launched`). Sent once per process for a packaged app. On a first install it is sent when the user clicks Install, after the opt-out on that screen has been saved. On later opens it is sent when the app starts. Also includes total system memory, the operating system version, and the GPU name when it is available. The operating system version contains numbers only: the macOS version (for example `26.6.2`), the Windows version (for example `10.0.26100`), or the Linux kernel version (for example `6.8.0`). On Linux only, it also includes the distribution name and version (for example `ubuntu-24.04`).

**Generation start** (`generate_started`). Sent when a generation begins, including one that is cancelled immediately after it is claimed. Also includes total system memory, the operating system version (numbers only), the GPU name, and, on Linux only, the distribution name and version. The operational details are:

- A random generation ID, and the attempt number when a job is retried
- Where it ran: the desktop app or a remote client on the local network, whether it started from Home or Gen Space, and whether the assistant queued it. Your messages to the assistant are never included
- What was requested: feature (for example text-to-video, image-to-video, audio-to-video, keyframes, multi-keyframe, retake, extend, or a Home LoRA recipe; Home records `keyframes` and Gen Space records `multi-keyframe`), image or video, local or LTX API execution, model, resolution, frames per second, and requested duration
- How many images were requested, for an image generation
- LoRA catalog IDs for built-in adapters. A custom LoRA is recorded only as a boolean, never as a file name or path
- How the prompt was passed: `raw` (sent as typed), `manually-enhanced` (the user ran Enhance), or `auto-enhanced` (the app rewrote it before generation). For `auto-enhanced`, also which enhancer rewrites it (Gemma, Qwen, Gemini, the LTX API, or fal) and whether that enhancer runs on your computer. The prompt text is never included
- For a local generation that starts from Home, when available: the GPU model, its total and free memory, and the type of drive that holds the models (NVMe, SSD, or HDD)

**Generation end** (`generate_ended`). Sent when that same generation succeeds, fails, or is cancelled. It does not repeat the start details. It carries only:

- The same generation ID and attempt, so it can be joined to the start
- The outcome: succeeded, failed, or cancelled
- How long the run took, in milliseconds
- An error code when the run failed, such as a capability or executor failure. The code is a fixed label, not an error message, a prompt, or a path
- How the models were loaded, for a local generation from Home that succeeded: fully loaded or streamed, and whether they were streamed from memory or from disk
- Who rewrote the prompt of a fal image, when it was rewritten: a local model, Gemini, or fal. The prompt text is never included

A generation that starts in the video editor is labeled `legacy-video-editor` in place of Gen Space. Nothing else about it changes.

**Video editor** (`editor_session_ended`, `editor_export_ended`). Every value is a fixed label, a yes or no, a range, or a duration. No project, timeline, clip, or file names are sent. No subtitle text, prompts, paths, or error messages are sent. Each event also records which editor sent it (`legacy-video-editor`).

- **Editor session ended** is sent once when you leave the editor, not for each action. If you leave within 1 second, nothing is sent. It records how long the editor was open and how many clips the project has, as ranges (for example `5-15m` and `6-20`), and whether you changed the project in that session.
- **Editor export ended** is sent when a video export finishes, fails, or is cancelled. It records the outcome, how long the export took, the codec, the clip count as a range, and a fixed error code when it failed.

## Opting out

Analytics is enabled by default. On the initial setup screen, **Opt out of basic analytics** is unchecked. Check it to turn collection off before you click Install. You can also turn it off or back on at any time in **Settings > General > Anonymous Analytics**. When disabled, no events are sent.

To disable telemetry before the first launch, create an `app_state.json` file in the app data folder, or set the flag if that file is already there:

```json
{ "analyticsEnabled": false }
```

App data folder locations:

- **Windows:** `%LOCALAPPDATA%\LTXDesktop\`
- **macOS:** `~/Library/Application Support/LTXDesktop/`
- **Linux:** `$XDG_DATA_HOME/LTXDesktop/` (default: `~/.local/share/LTXDesktop/`)

This method is relevant mainly to machines that are ineligible for local generation. Those machines skip the setup screen and so never show the checkbox. Your preference is respected immediately — no restart required. Development builds do not send events.

## Implementation

Electron is the only process that builds or sends the ingest payload. [`electron/analytics-payload.ts`](../electron/analytics-payload.ts) defines the event names; the detail keys allowed onto start and end events live in [`shared/generation-detail-keys.json`](../shared/generation-detail-keys.json) and [`shared/analytics-ended-details.json`](../shared/analytics-ended-details.json), which Electron imports directly. The Python forwarder checks the same lists. [`electron/analytics.ts`](../electron/analytics.ts) applies opt-out, retries, and the rate limit. It adds the hardware and operating system details (`ram_gb`, `gpu_name`, `os_version`, and on Linux `os_distro`) to launch and start events, then sends the event over HTTPS. Only Electron sets these four keys. A caller cannot supply them. Their definitions are in [`telemetry-schema.md`](./telemetry-schema.md). No third-party analytics SDKs are used.

The Python backend does not talk to the ingest host. It forwards an event name and operational details to the loopback receiver in [`electron/analytics-sink.ts`](../electron/analytics-sink.ts), which accepts generation start and end events and drops every other detail key. [`electron/main.ts`](../electron/main.ts) sends `launched` once per process: at startup when setup is already complete, when the user clicks Install on a first install, and when an API-only first run finishes setup without that screen. The renderer only signals that click, after the opt-out has been saved. It cannot attach details or choose the ingest payload.

The renderer can send one more event: `editor_session_ended`. Electron checks it against the strict schema in [`shared/editor-analytics/schema.ts`](../shared/editor-analytics/schema.ts) and rejects any key or value that is not on the fixed lists. The renderer cannot send any other event, and Electron does not add hardware details to editor events. Electron measures `editor_export_ended` itself in [`electron/export/export-handler.ts`](../electron/export/export-handler.ts).
