import crypto from "node:crypto";
import { execFile } from "node:child_process";
import fs from "node:fs";
import path from "node:path";
import { promisify } from "node:util";
import express from "express";
import ffmpegPath from "ffmpeg-static";
import { z } from "zod";
import { GoogleGenAI } from "@google/genai";
import { McpServer } from "@modelcontextprotocol/sdk/server/mcp.js";
import { StreamableHTTPServerTransport } from "@modelcontextprotocol/sdk/server/streamableHttp.js";

const execFileAsync = promisify(execFile);

const PORT = Number(process.env.PORT || 8080);
const MCP_BEARER_TOKEN = process.env.MCP_BEARER_TOKEN;
const PUBLIC_BASE_URL = (process.env.PUBLIC_BASE_URL || `http://localhost:${PORT}`).replace(/\/$/, "");

const CARTESIA_API_KEY = process.env.CARTESIA_API_KEY;
const CARTESIA_VERSION = process.env.CARTESIA_VERSION || "2026-08-14";
const CARTESIA_MODEL_ID = process.env.CARTESIA_MODEL_ID || "sonic-3.6";

const SPEKO_API_KEY = process.env.SPEKO_API_KEY;
const SPEKO_ROUTER_URL = (process.env.SPEKO_ROUTER_URL || "https://router.speko.com").replace(/\/$/, "");

const TTSFORFREE_API_KEY = process.env.TTSFORFREE_API_KEY || "";
const TTSFORFREE_BASE_URL = (process.env.TTSFORFREE_BASE_URL || "https://api.ttsforfree.com").replace(/\/$/, "");
const TTSFORFREE_DEFAULT_VOICE = process.env.TTSFORFREE_DEFAULT_VOICE || "";

const OPENMONTAGE_API_URL = (process.env.OPENMONTAGE_API_URL || "").replace(/\/$/, "");
const OPENMONTAGE_API_KEY = process.env.OPENMONTAGE_API_KEY || "";

const WEBHOOK_URL = process.env.WEBHOOK_URL || "";
const REMOTE_VIDEO_WORKER_URL = (process.env.REMOTE_VIDEO_WORKER_URL || "").replace(/\/$/, "");
const REMOTE_VIDEO_WORKER_SECRET = process.env.REMOTE_VIDEO_WORKER_SECRET || "";

const SUPABASE_URL = (process.env.SUPABASE_URL || "").replace(/\/$/, "");
const SUPABASE_SERVICE_ROLE_KEY = process.env.SUPABASE_SERVICE_ROLE_KEY || "";
const SUPABASE_BUCKET = process.env.SUPABASE_BUCKET || "bangla-dub-vault";

let CARTESIA_VOICE_MAP = {};
try { if (process.env.CARTESIA_VOICE_MAP_JSON) CARTESIA_VOICE_MAP = JSON.parse(process.env.CARTESIA_VOICE_MAP_JSON); } catch {}
let TTSFORFREE_VOICE_MAP = {};
try { if (process.env.TTSFORFREE_VOICE_MAP_JSON) TTSFORFREE_VOICE_MAP = JSON.parse(process.env.TTSFORFREE_VOICE_MAP_JSON); } catch {}

const MEDIA_DIR = path.resolve("/tmp/media");
const JOBS_DIR = path.resolve("/tmp/jobs");
fs.mkdirSync(MEDIA_DIR, { recursive: true });
fs.mkdirSync(JOBS_DIR, { recursive: true });

const ai = new GoogleGenAI({ apiKey: process.env.GEMINI_API_KEY });
const GEMINI_VOICES = ["Puck", "Charon", "Kore", "Fenrir", "Aoede", "Leda", "Orus", "Zephyr"];
const DEFAULT_GEMINI_VOICES = { narrator: "Charon", shah: "Fenrir", khalid: "Orus", commander: "Puck", commanders: "Puck" };

const safeFile = (dir, name) => path.join(dir, path.basename(name));
const sleep = (ms) => new Promise((r) => setTimeout(r, ms));
const removeIfExists = (p) => { try { if (p && fs.existsSync(p)) fs.unlinkSync(p); } catch {} };

function hasSupabaseStorage() {
  return Boolean(SUPABASE_URL && SUPABASE_SERVICE_ROLE_KEY && SUPABASE_BUCKET);
}
function supabasePublicUrl(objectKey) {
  return `${SUPABASE_URL}/storage/v1/object/public/${SUPABASE_BUCKET}/${objectKey}`;
}
function guessContentType(fileName) {
  const ext = path.extname(fileName).toLowerCase();
  if (ext === ".mp4") return "video/mp4";
  if (ext === ".mp3") return "audio/mpeg";
  if (ext === ".wav") return "audio/wav";
  if (ext === ".srt") return "application/x-subrip";
  if (ext === ".json") return "application/json";
  return "application/octet-stream";
}

async function uploadBufferToSupabase(objectKey, buffer, contentType) {
  const endpoint = `${SUPABASE_URL}/storage/v1/object/${SUPABASE_BUCKET}/${objectKey}`;
  const res = await fetch(endpoint, {
    method: "POST",
    headers: {
      Authorization: `Bearer ${SUPABASE_SERVICE_ROLE_KEY}`,
      apikey: SUPABASE_SERVICE_ROLE_KEY,
      "Content-Type": contentType,
      "x-upsert": "true",
    },
    body: buffer,
  });
  if (!res.ok) throw new Error(`Supabase upload failed (${res.status}): ${await res.text()}`);
}

async function publishMediaFile(fileName, { cleanupLocal = false } = {}) {
  const filePath = path.join(MEDIA_DIR, fileName);
  const localUrl = `${PUBLIC_BASE_URL}/media/${fileName}`;
  if (!hasSupabaseStorage()) return localUrl;
  try {
    const objectKey = `dubbing/${fileName}`;
    await uploadBufferToSupabase(objectKey, fs.readFileSync(filePath), guessContentType(fileName));
    if (cleanupLocal) removeIfExists(filePath);
    return supabasePublicUrl(objectKey);
  } catch {
    return localUrl;
  }
}

async function fetchToLocal(inputFileOrUrl, fallbackExt = ".mp4") {
  if (/^https?:\/\//i.test(inputFileOrUrl)) {
    const res = await fetch(inputFileOrUrl);
    if (!res.ok) throw new Error(`Download failed (${res.status}): ${inputFileOrUrl}`);
    const outPath = path.join(MEDIA_DIR, `dl_${crypto.randomUUID()}${fallbackExt}`);
    fs.writeFileSync(outPath, Buffer.from(await res.arrayBuffer()));
    return { path: outPath, temp: true };
  }
  return { path: safeFile(MEDIA_DIR, inputFileOrUrl), temp: false };
}

async function loadManifest(projectId) {
  const localPath = path.join(JOBS_DIR, `${projectId}_manifest.json`);
  const objectKey = `manifests/${projectId}.json`;
  if (hasSupabaseStorage()) {
    try {
      const res = await fetch(supabasePublicUrl(objectKey), { cache: "no-store" });
      if (res.ok) {
        const text = await res.text();
        fs.writeFileSync(localPath, text, "utf8");
        return JSON.parse(text);
      }
    } catch {}
  }
  if (fs.existsSync(localPath)) return JSON.parse(fs.readFileSync(localPath, "utf8"));
  return { projectId, chunks: {}, updatedAt: new Date().toISOString() };
}

async function saveManifest(projectId, manifest) {
  manifest.updatedAt = new Date().toISOString();
  const payload = JSON.stringify(manifest, null, 2);
  fs.writeFileSync(path.join(JOBS_DIR, `${projectId}_manifest.json`), payload, "utf8");
  if (hasSupabaseStorage()) {
    try { await uploadBufferToSupabase(`manifests/${projectId}.json`, Buffer.from(payload, "utf8"), "application/json"); } catch {}
  }
}

function buildOpenMontageTimeline(projectId, manifest, options = {}) {
  const sortedChunks = Object.entries(manifest.chunks || {})
    .map(([idx, data]) => ({ index: Number(idx), ...data }))
    .sort((a, b) => a.index - b.index);

  const audioTrack = [];
  const subtitleTrack = [];
  const videoTrack = [];

  for (const ch of sortedChunks) {
    if (ch.audioUrl) audioTrack.push({ chunkIndex: ch.index, fileName: ch.audioFile, url: ch.audioUrl, role: "bangla_dub_voice" });
    if (ch.srtUrl) subtitleTrack.push({ chunkIndex: ch.index, fileName: ch.srtFile, url: ch.srtUrl, language: "bn" });
    if (ch.videoUrl) videoTrack.push({ chunkIndex: ch.index, fileName: ch.videoFile, url: ch.videoUrl });
  }

  return {
    schema: "openmontage-timeline/v1",
    projectId,
    generatedAt: new Date().toISOString(),
    sourceVideoUrl: options.sourceVideoUrl || null,
    backgroundMusicUrl: options.backgroundMusicUrl || null,
    logoBlur: options.logoBlur || null,
    tracks: { video: videoTrack, audio: audioTrack, subtitles: subtitleTrack },
    chunkCount: sortedChunks.length,
  };
}

async function syncWithOpenMontage(timeline, { forwardToWorkerIfMissing = false } = {}) {
  const objectKey = `openmontage/${timeline.projectId}_timeline.json`;
  let manifestUrl = null;

  if (hasSupabaseStorage()) {
    try {
      await uploadBufferToSupabase(objectKey, Buffer.from(JSON.stringify(timeline, null, 2), "utf8"), "application/json");
      manifestUrl = supabasePublicUrl(objectKey);
    } catch {}
  }

  if (OPENMONTAGE_API_URL) {
    const headers = { "Content-Type": "application/json" };
    if (OPENMONTAGE_API_KEY) headers.Authorization = `Bearer ${OPENMONTAGE_API_KEY}`;
    const res = await fetch(`${OPENMONTAGE_API_URL}/projects/import`, {
      method: "POST",
      headers,
      body: JSON.stringify({ ...timeline, manifestUrl }),
    });
    const bodyText = await res.text();
    if (!res.ok) throw new Error(`OpenMontage API ${res.status}: ${bodyText}`);
    return { mode: "remote_api", manifestUrl, response: bodyText };
  }

  if (forwardToWorkerIfMissing && REMOTE_VIDEO_WORKER_URL) {
    const workerRes = await forwardToWorker("openmontage_export", { timeline, manifestUrl });
    return { mode: "remote_worker_fallback", manifestUrl, response: workerRes };
  }

  return { mode: "supabase_manifest_only", manifestUrl };
}

function resolveGeminiVoice(speaker, customMap = {}, fallback = "Kore") {
  const key = (speaker || "").trim().toLowerCase();
  for (const [k, v] of Object.entries(customMap)) if (k.toLowerCase() === key && v) return v;
  for (const [k, v] of Object.entries(DEFAULT_GEMINI_VOICES)) if (key.includes(k)) return v;
  return fallback;
}
function resolveCartesiaVoice(speaker, explicitId, customMap = {}) {
  if (explicitId) return explicitId;
  const key = (speaker || "").trim().toLowerCase();
  for (const [k, v] of Object.entries(customMap)) if (k.toLowerCase() === key && v) return v;
  for (const [k, v] of Object.entries(CARTESIA_VOICE_MAP)) if (key.includes(k) && v) return v;
  return null;
}
function resolveTtsForFreeVoice(speaker, explicitVoice, customMap = {}) {
  if (explicitVoice) return explicitVoice;
  const key = (speaker || "").trim().toLowerCase();
  for (const [k, v] of Object.entries(customMap)) if (k.toLowerCase() === key && v) return v;
  for (const [k, v] of Object.entries(TTSFORFREE_VOICE_MAP)) if (k.toLowerCase() === key && v) return v;
  return TTSFORFREE_DEFAULT_VOICE || null;
}

async function saveAudioAsValidWav(base64Data, mimeType, outBaseName) {
  const rawBuf = Buffer.from(base64Data, "base64");
  const wavFile = `${outBaseName}.wav`;
  const wavPath = path.join(MEDIA_DIR, wavFile);
  if (/wav/i.test(mimeType || "")) { fs.writeFileSync(wavPath, rawBuf); return wavFile; }
  const ext = /mp3|mpeg/i.test(mimeType || "") ? "mp3" : "pcm";
  const tmpPath = path.join(MEDIA_DIR, `${outBaseName}.${ext}`);
  fs.writeFileSync(tmpPath, rawBuf);
  const args = ext === "pcm"
    ? ["-y", "-f", "s16le", "-ar", "24000", "-ac", "1", "-i", tmpPath, "-c:a", "pcm_s16le", wavPath]
    : ["-y", "-i", tmpPath, "-ar", "24000", "-ac", "1", "-c:a", "pcm_s16le", wavPath];
  await execFileAsync(ffmpegPath, args);
  removeIfExists(tmpPath);
  return wavFile;
}

async function generateGeminiAudio(text, voiceName) {
  let delayMs = 20000;
  for (let attempt = 1; attempt <= 3; attempt++) {
    try {
      const res = await ai.models.generateContent({
        model: "gemini-2.5-flash-preview-tts",
        contents: text,
        config: { responseModalities: ["AUDIO"], speechConfig: { voiceConfig: { prebuiltVoiceConfig: { voiceName } } } },
      });
      const part = res.candidates?.[0]?.content?.parts?.find((p) => p.inlineData?.data);
      if (!part?.inlineData?.data) throw new Error("Empty Gemini audio");
      return await saveAudioAsValidWav(part.inlineData.data, part.inlineData.mimeType, crypto.randomUUID());
    } catch (err) {
      const msg = String(err?.message || err);
      const isLimit = msg.includes("429") || /quota|rate|resource_exhausted/i.test(msg);
      if (!isLimit || attempt === 3) throw err;
      await sleep(delayMs);
      delayMs = Math.min(delayMs * 1.5, 65000);
    }
  }
}

async function generateCartesiaAudio(text, voiceId) {
  if (!CARTESIA_API_KEY || !voiceId) throw new Error("Cartesia key or voiceId missing");
  const res = await fetch("https://api.cartesia.ai/tts/bytes", {
    method: "POST",
    headers: { Authorization: `Bearer ${CARTESIA_API_KEY}`, "Cartesia-Version": CARTESIA_VERSION, "Content-Type": "application/json" },
    body: JSON.stringify({
      model_id: CARTESIA_MODEL_ID,
      transcript: text,
      voice: { mode: "id", id: voiceId },
      output_format: { container: "wav", encoding: "pcm_s16le", sample_rate: 24000 },
    }),
  });
  if (!res.ok) throw new Error(`Cartesia ${res.status}: ${await res.text()}`);
  const file = `${crypto.randomUUID()}.wav`;
  fs.writeFileSync(path.join(MEDIA_DIR, file), Buffer.from(await res.arrayBuffer()));
  return file;
}

async function generateSpekoAudio(text, language = "bn") {
  if (!SPEKO_API_KEY) throw new Error("SPEKO_API_KEY missing");
  const id = crypto.randomUUID();
  const res = await fetch(`${SPEKO_ROUTER_URL}/v1/tts/speech`, {
    method: "POST",
    headers: { Authorization: `Bearer ${SPEKO_API_KEY}`, "Idempotency-Key": `tts-${id}`, "Content-Type": "application/json" },
    body: JSON.stringify({ routing: { mode: "auto", objective: "balanced" }, input: text, language, audio: { encoding: "wav" } }),
  });
  if (!res.ok) throw new Error(`Speko ${res.status}: ${await res.text()}`);
  const rawPath = path.join(MEDIA_DIR, `${id}_speko_raw`);
  fs.writeFileSync(rawPath, Buffer.from(await res.arrayBuffer()));
  const outFile = `${id}_speko.wav`;
  await execFileAsync(ffmpegPath, ["-y", "-i", rawPath, "-ar", "24000", "-ac", "1", "-c:a", "pcm_s16le", path.join(MEDIA_DIR, outFile)]);
  removeIfExists(rawPath);
  return outFile;
}

async function generateTtsForFreeAudio(text, voice) {
  if (!TTSFORFREE_API_KEY) throw new Error("TTSFORFREE_API_KEY missing");
  const headers = { "X-API-Key": TTSFORFREE_API_KEY, "Content-Type": "application/json" };
  const payload = voice ? { Texts: text, Voice: voice } : { Texts: text };
  const createRes = await fetch(`${TTSFORFREE_BASE_URL}/api/TTS/CreateBy`, { method: "POST", headers, body: JSON.stringify(payload) });
  if (!createRes.ok) throw new Error(`TTSForFree CreateBy ${createRes.status}: ${await createRes.text()}`);
  const created = await createRes.json();
  const jobId = created?.Id ?? created?.id ?? created?.data?.Id;
  if (!jobId) throw new Error("TTSForFree did not return a job Id");

  let audioUrl = null;
  for (let i = 0; i < 24; i++) {
    await sleep(5000);
    const stRes = await fetch(`${TTSFORFREE_BASE_URL}/api/TTS/Status/${jobId}`, { headers: { "X-API-Key": TTSFORFREE_API_KEY } });
    if (!stRes.ok) continue;
    const st = await stRes.json();
    const status = String(st?.Status ?? st?.status ?? "").toUpperCase();
    if (status === "ERROR" || status === "FAILED") throw new Error(`TTSForFree job ${jobId} failed`);
    const url = st?.Data ?? st?.data ?? st?.Url ?? st?.url;
    if (status === "SUCCESS" && typeof url === "string" && url.startsWith("http")) { audioUrl = url; break; }
  }
  if (!audioUrl) throw new Error(`TTSForFree job ${jobId} timed out`);

  const dlRes = await fetch(audioUrl);
  if (!dlRes.ok) throw new Error(`TTSForFree download failed: ${dlRes.status}`);
  const id = crypto.randomUUID();
  const rawPath = path.join(MEDIA_DIR, `${id}_tff_raw.mp3`);
  fs.writeFileSync(rawPath, Buffer.from(await dlRes.arrayBuffer()));
  const outFile = `${id}_tff.wav`;
  await execFileAsync(ffmpegPath, ["-y", "-i", rawPath, "-ar", "24000", "-ac", "1", "-c:a", "pcm_s16le", path.join(MEDIA_DIR, outFile)]);
  removeIfExists(rawPath);
  return outFile;
}

async function synthLineWithFallback(line, provider, gMap, cMap, tMap) {
  const gVoice = line.voiceName || resolveGeminiVoice(line.speaker, gMap);
  const cVoice = resolveCartesiaVoice(line.speaker, line.cartesiaVoiceId, cMap);
  const tVoice = resolveTtsForFreeVoice(line.speaker, line.ttsForFreeVoice, tMap);
  const attempts =
    provider === "ttsforfree" ? [() => generateTtsForFreeAudio(line.text, tVoice)]
    : provider === "cartesia" ? [() => generateCartesiaAudio(line.text, cVoice)]
    : provider === "speko" ? [() => generateSpekoAudio(line.text, "bn")]
    : provider === "gemini" ? [() => generateGeminiAudio(line.text, gVoice)]
    : [
        () => generateTtsForFreeAudio(line.text, tVoice),
        () => generateCartesiaAudio(line.text, cVoice),
        () => generateGeminiAudio(line.text, gVoice),
        () => generateSpekoAudio(line.text, "bn"),
      ];
  let lastErr;
  for (const fn of attempts) {
    try { return await fn(); } catch (e) { lastErr = e; }
  }
  throw lastErr;
}

function formatSrtTime(sec) {
  const ms = Math.max(0, Math.round(sec * 1000));
  return `${String(Math.floor(ms / 3600000)).padStart(2, "0")}:${String(Math.floor((ms % 3600000) / 60000)).padStart(2, "0")}:${String(Math.floor((ms % 60000) / 1000)).padStart(2, "0")},${String(ms % 1000).padStart(3, "0")}`;
}

async function probeDurationSec(filePath) {
  try {
    const { stderr } = await execFileAsync(ffmpegPath, ["-i", filePath]);
    const match = stderr.match(/Duration:\s*(\d+):(\d+):(\d+(?:\.\d+)?)/);
    return match ? Number(match[1]) * 3600 + Number(match[2]) * 60 + Number(match[3]) : 3;
  } catch (err) {
    const match = String(err?.stderr || "").match(/Duration:\s*(\d+):(\d+):(\d+(?:\.\d+)?)/);
    return match ? Number(match[1]) * 3600 + Number(match[2]) * 60 + Number(match[3]) : 3;
  }
}

async function forwardToWorker(action, payload) {
  if (!REMOTE_VIDEO_WORKER_URL) return null;
  const headers = { "Content-Type": "application/json" };
  if (REMOTE_VIDEO_WORKER_SECRET) headers["Authorization"] = `Bearer ${REMOTE_VIDEO_WORKER_SECRET}`;
  const res = await fetch(`${REMOTE_VIDEO_WORKER_URL}/job`, {
    method: "POST",
    headers,
    body: JSON.stringify({ action, payload }),
  });
  const text = await res.text();
  if (!res.ok) throw new Error(`Remote worker ${res.status}: ${text}`);
  return text;
}

const app = express();
app.use(express.json({ limit: "25mb" }));
app.use("/media", express.static(MEDIA_DIR));

app.get("/health", (_req, res) => {
  res.json({
    ok: true,
    version: "3.7.0",
    supabaseConfigured: hasSupabaseStorage(),
    remoteWorkerConfigured: Boolean(REMOTE_VIDEO_WORKER_URL),
    openMontageConfigured: Boolean(OPENMONTAGE_API_URL),
    providers: {
      gemini: Boolean(process.env.GEMINI_API_KEY),
      cartesia: Boolean(CARTESIA_API_KEY),
      speko: Boolean(SPEKO_API_KEY),
      ttsforfree: Boolean(TTSFORFREE_API_KEY),
    },
  });
});

app.use("/mcp", (req, res, next) => {
  if (!MCP_BEARER_TOKEN) return next();
  if (req.headers.authorization !== `Bearer ${MCP_BEARER_TOKEN}`) return res.status(401).json({ error: "Unauthorized" });
  next();
});

function buildServer() {
  const server = new McpServer({ name: "bangla-dubbing-studio-mcp", version: "3.7.0" });

  server.registerTool("plan_long_video_chunks", {
    description: "Plan 1-2h video chunks.",
    inputSchema: { projectId: z.string().min(1), totalDurationSec: z.number().int().min(180).max(14400).default(7200), chunkSec: z.number().int().min(30).max(600).default(120) },
  }, async ({ projectId, totalDurationSec, chunkSec }) => {
    const chunks = [];
    for (let i = 0, start = 0; start < totalDurationSec; i++, start += chunkSec) {
      chunks.push({ index: i, startSec: start, durationSec: Math.min(chunkSec, totalDurationSec - start) });
    }
    return { content: [{ type: "text", text: JSON.stringify({ projectId, totalChunks: chunks.length, sample: chunks.slice(0, 5) }, null, 2) }] };
  });

  server.registerTool("dub_long_video_chunk", {
    description: "Generate multi-speaker Bangla audio (-16 LUFS) + SRT + Supabase manifest.",
    inputSchema: {
      projectId: z.string().min(1),
      chunkIndex: z.number().int().min(0),
      lines: z.array(z.object({
        speaker: z.string().min(1),
        text: z.string().min(1).max(1500),
        voiceName: z.string().optional(),
        cartesiaVoiceId: z.string().optional(),
        ttsForFreeVoice: z.string().optional(),
        pauseAfterSec: z.number().min(0).max(3).optional().default(0.2),
      })).min(1).max(25),
      provider: z.enum(["auto", "ttsforfree", "cartesia", "gemini", "speko"]).optional().default("auto"),
      geminiVoiceMap: z.record(z.string(), z.string()).optional(),
      cartesiaVoiceMap: z.record(z.string(), z.string()).optional(),
      ttsForFreeVoiceMap: z.record(z.string(), z.string()).optional(),
    },
  }, async ({ projectId, chunkIndex, lines, provider, geminiVoiceMap, cartesiaVoiceMap, ttsForFreeVoiceMap }) => {
    const manifest = await loadManifest(projectId);
    const tag = `${projectId}_c${String(chunkIndex).padStart(3, "0")}`;
    const segPaths = [];
    const srtBlocks = [];
    const tempFiles = [];
    let cursor = 0;

    for (let i = 0; i < lines.length; i++) {
      const line = lines[i];
      const rawFile = await synthLineWithFallback(line, provider, geminiVoiceMap, cartesiaVoiceMap, ttsForFreeVoiceMap);
      const rawPath = path.join(MEDIA_DIR, rawFile);
      const normPath = path.join(MEDIA_DIR, `${tag}_l${i}.wav`);
      await execFileAsync(ffmpegPath, [
        "-y", "-i", rawPath,
        "-af", `loudnorm=I=-16:TP=-1.5:LRA=11,apad=pad_dur=${line.pauseAfterSec}`,
        "-ar", "24000", "-ac", "1", "-c:a", "pcm_s16le", normPath,
      ]);
      const dur = await probeDurationSec(normPath);
      srtBlocks.push(`${i + 1}\n${formatSrtTime(cursor)} --> ${formatSrtTime(cursor + dur)}\n[${line.speaker}] ${line.text}\n`);
      cursor += dur;
      segPaths.push(normPath);
      tempFiles.push(rawPath, normPath);
    }

    const listPath = path.join(MEDIA_DIR, `${tag}_concat.txt`);
    fs.writeFileSync(listPath, segPaths.map((p) => `file '${p}'`).join("\n"));
    tempFiles.push(listPath);

    const audioFile = `${tag}_dub.mp3`;
    await execFileAsync(ffmpegPath, ["-y", "-f", "concat", "-safe", "0", "-i", listPath, "-c:a", "libmp3lame", "-b:a", "192k", path.join(MEDIA_DIR, audioFile)]);
    const srtFile = `${tag}_dub.srt`;
    fs.writeFileSync(path.join(MEDIA_DIR, srtFile), srtBlocks.join("\n"), "utf8");

    const audioUrl = await publishMediaFile(audioFile, { cleanupLocal: true });
    const srtUrl = await publishMediaFile(srtFile, { cleanupLocal: true });
    tempFiles.forEach(removeIfExists);

    manifest.chunks[chunkIndex] = { audioFile, audioUrl, srtFile, srtUrl, doneAt: new Date().toISOString() };
    await saveManifest(projectId, manifest);
    return { content: [{ type: "text", text: JSON.stringify(manifest.chunks[chunkIndex], null, 2) }] };
  });

  server.registerTool("long_video_status", {
    description: "Check completed and missing chunks from Supabase/local manifest.",
    inputSchema: { projectId: z.string().min(1), totalChunks: z.number().int().min(1) },
  }, async ({ projectId, totalChunks }) => {
    const manifest = await loadManifest(projectId);
    const done = Object.keys(manifest.chunks).map(Number).sort((a, b) => a - b);
    const missing = [];
    for (let i = 0; i < totalChunks; i++) if (!done.includes(i)) missing.push(i);
    return { content: [{ type: "text", text: JSON.stringify({ projectId, doneCount: done.length, totalChunks, missingPreview: missing.slice(0, 25) }) }] };
  });

  server.registerTool("trim_video_clip", {
    description: "Trim a video (accepts filename or URL). Uses remote worker if configured.",
    inputSchema: { videoSource: z.string().min(1), startSec: z.number().min(0), durationSec: z.number().min(1).max(7200), outputName: z.string().optional() },
  }, async (args) => {
    if (REMOTE_VIDEO_WORKER_URL) return { content: [{ type: "text", text: await forwardToWorker("trim", args) }] };
    const src = await fetchToLocal(args.videoSource, ".mp4");
    const outFile = path.basename(args.outputName || `trim_${Date.now()}.mp4`);
    await execFileAsync(ffmpegPath, ["-y", "-ss", String(args.startSec), "-t", String(args.durationSec), "-i", src.path, "-c", "copy", path.join(MEDIA_DIR, outFile)]);
    if (src.temp) removeIfExists(src.path);
    return { content: [{ type: "text", text: JSON.stringify({ file: outFile, url: await publishMediaFile(outFile, { cleanupLocal: true }) }, null, 2) }] };
  });

  server.registerTool("blur_video_logo", {
    description: "Blur a logo/display box on a video (accepts filename or URL). Uses remote worker if configured.",
    inputSchema: { videoSource: z.string().min(1), x: z.number().int().min(0), y: z.number().int().min(0), w: z.number().int().min(1), h: z.number().int().min(1), outputName: z.string().optional() },
  }, async (args) => {
    if (REMOTE_VIDEO_WORKER_URL) return { content: [{ type: "text", text: await forwardToWorker("blur_logo", args) }] };
    const src = await fetchToLocal(args.videoSource, ".mp4");
    const outFile = path.basename(args.outputName || `blur_${Date.now()}.mp4`);
    const filter = `[0:v]crop=${args.w}:${args.h}:${args.x}:${args.y},boxblur=16:2[fg];[0:v][fg]overlay=${args.x}:${args.y}`;
    await execFileAsync(ffmpegPath, ["-y", "-i", src.path, "-filter_complex", filter, "-c:v", "libx264", "-preset", "veryfast", "-crf", "23", "-c:a", "copy", path.join(MEDIA_DIR, outFile)]);
    if (src.temp) removeIfExists(src.path);
    return { content: [{ type: "text", text: JSON.stringify({ file: outFile, url: await publishMediaFile(outFile, { cleanupLocal: true }) }, null, 2) }] };
  });

  server.registerTool("burn_subtitles_video", {
    description: "Burn an SRT subtitle onto a video (accepts filenames or URLs). Uses remote worker if configured.",
    inputSchema: { videoSource: z.string().min(1), srtSource: z.string().min(1), outputName: z.string().optional() },
  }, async (args) => {
    if (REMOTE_VIDEO_WORKER_URL) return { content: [{ type: "text", text: await forwardToWorker("burn_srt", args) }] };
    const vid = await fetchToLocal(args.videoSource, ".mp4");
    const srt = await fetchToLocal(args.srtSource, ".srt");
    const outFile = path.basename(args.outputName || `sub_${Date.now()}.mp4`);
    await execFileAsync(ffmpegPath, ["-y", "-i", vid.path, "-vf", `subtitles=${srt.path}`, "-c:v", "libx264", "-preset", "veryfast", "-crf", "23", "-c:a", "copy", path.join(MEDIA_DIR, outFile)]);
    if (vid.temp) removeIfExists(vid.path);
    if (srt.temp) removeIfExists(srt.path);
    return { content: [{ type: "text", text: JSON.stringify({ file: outFile, url: await publishMediaFile(outFile, { cleanupLocal: true }) }, null, 2) }] };
  });

  server.registerTool("concat_video_chunks", {
    description: "Merge multiple MP4 chunk URLs/files into one final video. Uses remote worker if configured.",
    inputSchema: { videoSources: z.array(z.string().min(1)).min(2), outputName: z.string().optional() },
  }, async (args) => {
    if (REMOTE_VIDEO_WORKER_URL) return { content: [{ type: "text", text: await forwardToWorker("concat", args) }] };
    const locals = [];
    for (const s of args.videoSources) locals.push(await fetchToLocal(s, ".mp4"));
    const listPath = path.join(MEDIA_DIR, `concat_${Date.now()}.txt`);
    fs.writeFileSync(listPath, locals.map((l) => `file '${l.path}'`).join("\n"));
    const outFile = path.basename(args.outputName || `final_${Date.now()}.mp4`);
    await execFileAsync(ffmpegPath, ["-y", "-f", "concat", "-safe", "0", "-i", listPath, "-c", "copy", path.join(MEDIA_DIR, outFile)]);
    locals.forEach((l) => { if (l.temp) removeIfExists(l.path); });
    removeIfExists(listPath);
    return { content: [{ type: "text", text: JSON.stringify({ file: outFile, url: await publishMediaFile(outFile, { cleanupLocal: true }) }, null, 2) }] };
  });

  server.registerTool("export_openmontage_timeline", {
    description: "Build an OpenMontage timeline JSON from project chunks, save to Supabase, and sync to OPENMONTAGE_API_URL or remote worker.",
    inputSchema: {
      projectId: z.string().min(1),
      sourceVideoUrl: z.string().url().optional(),
      backgroundMusicUrl: z.string().url().optional(),
      logoBlur: z.object({ x: z.number().int().min(0), y: z.number().int().min(0), w: z.number().int().min(1), h: z.number().int().min(1) }).optional(),
      forwardToWorkerIfMissing: z.boolean().optional().default(false),
    },
  }, async ({ projectId, sourceVideoUrl, backgroundMusicUrl, logoBlur, forwardToWorkerIfMissing }) => {
    const manifest = await loadManifest(projectId);
    const timeline = buildOpenMontageTimeline(projectId, manifest, { sourceVideoUrl, backgroundMusicUrl, logoBlur });
    const syncResult = await syncWithOpenMontage(timeline, { forwardToWorkerIfMissing });
    return { content: [{ type: "text", text: JSON.stringify({ ok: true, syncResult, timeline }, null, 2) }] };
  });

  server.registerTool("notify_webhook", {
    description: "Send final media URL and summary to WEBHOOK_URL.",
    inputSchema: { title: z.string().min(1), url: z.string().url(), notes: z.string().optional().default("") },
  }, async ({ title, url, notes }) => {
    if (!WEBHOOK_URL) return { content: [{ type: "text", text: "WEBHOOK_URL not configured." }] };
    const res = await fetch(WEBHOOK_URL, { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ content: `**${title}**\n${url}\n${notes}`.trim() }) });
    return { content: [{ type: "text", text: `Webhook status: ${res.status}` }] };
  });

  server.registerTool("list_voices", { description: "List Gemini TTS voices.", inputSchema: {} }, async () => ({
    content: [{ type: "text", text: GEMINI_VOICES.join(", ") }],
  }));

  return server;
}

app.post("/mcp", async (req, res) => {
  const server = buildServer();
  const transport = new StreamableHTTPServerTransport({ sessionIdGenerator: undefined });
  res.on("close", () => { transport.close(); server.close(); });
  await server.connect(transport);
  await transport.handleRequest(req, res, req.body);
});

app.listen(PORT, () => console.error(`MCP v3.7.0 listening on ${PUBLIC_BASE_URL}/mcp`));
