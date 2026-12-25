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
const WEBHOOK_URL = process.env.WEBHOOK_URL || "";

let CARTESIA_VOICE_MAP = {};
try {
  if (process.env.CARTESIA_VOICE_MAP_JSON) {
    CARTESIA_VOICE_MAP = JSON.parse(process.env.CARTESIA_VOICE_MAP_JSON);
  }
} catch {
  CARTESIA_VOICE_MAP = {};
}

const MEDIA_DIR = path.resolve("/tmp/media");
const VOICE_DIR = path.resolve("/tmp/voices");
const JOBS_DIR = path.resolve("/tmp/jobs");
fs.mkdirSync(MEDIA_DIR, { recursive: true });
fs.mkdirSync(VOICE_DIR, { recursive: true });
fs.mkdirSync(JOBS_DIR, { recursive: true });

const ai = new GoogleGenAI({ apiKey: process.env.GEMINI_API_KEY });
const GEMINI_VOICES = ["Puck", "Charon", "Kore", "Fenrir", "Aoede", "Leda", "Orus", "Zephyr"];
const DEFAULT_GEMINI_VOICES = {
  narrator: "Charon",
  shah: "Fenrir",
  khalid: "Orus",
  commander: "Puck",
  commanders: "Puck",
};

let s3Client = null;
let s3Mods = null;
const R2_BUCKET = process.env.R2_BUCKET || "";
const R2_PUBLIC_BASE_URL = (process.env.R2_PUBLIC_BASE_URL || "").replace(/\/$/, "");

if (
  R2_BUCKET &&
  process.env.R2_ENDPOINT &&
  process.env.R2_ACCESS_KEY_ID &&
  process.env.R2_SECRET_ACCESS_KEY
) {
  try {
    s3Mods = await import("@aws-sdk/client-s3");
    s3Client = new s3Mods.S3Client({
      region: "auto",
      endpoint: process.env.R2_ENDPOINT,
      credentials: {
        accessKeyId: process.env.R2_ACCESS_KEY_ID,
        secretAccessKey: process.env.R2_SECRET_ACCESS_KEY,
      },
    });
  } catch {
    s3Client = null;
  }
}

async function publishMediaFile(fileName) {
  const localUrl = `${PUBLIC_BASE_URL}/media/${fileName}`;
  if (!s3Client || !s3Mods || !R2_BUCKET) return localUrl;

  try {
    const filePath = path.join(MEDIA_DIR, fileName);
    const ext = path.extname(fileName).toLowerCase();
    const contentType =
      ext === ".mp4"
        ? "video/mp4"
        : ext === ".mp3"
          ? "audio/mpeg"
          : ext === ".wav"
            ? "audio/wav"
            : ext === ".srt"
              ? "application/x-subrip"
              : "application/octet-stream";

    await s3Client.send(
      new s3Mods.PutObjectCommand({
        Bucket: R2_BUCKET,
        Key: `dubbing/${fileName}`,
        Body: fs.readFileSync(filePath),
        ContentType: contentType,
      })
    );
    return R2_PUBLIC_BASE_URL ? `${R2_PUBLIC_BASE_URL}/dubbing/${fileName}` : localUrl;
  } catch {
    return localUrl;
  }
}

async function loadManifestR2(projectId) {
  const localPath = path.join(JOBS_DIR, `${projectId}_manifest.json`);
  if (s3Client && s3Mods && R2_BUCKET) {
    try {
      const obj = await s3Client.send(
        new s3Mods.GetObjectCommand({ Bucket: R2_BUCKET, Key: `manifests/${projectId}.json` })
      );
      const bodyStr = await obj.Body.transformToString();
      fs.writeFileSync(localPath, bodyStr, "utf8");
      return JSON.parse(bodyStr);
    } catch {}
  }
  if (fs.existsSync(localPath)) return JSON.parse(fs.readFileSync(localPath, "utf8"));
  return { projectId, chunks: {}, updatedAt: new Date().toISOString() };
}

async function saveManifestR2(projectId, manifest) {
  manifest.updatedAt = new Date().toISOString();
  const localPath = path.join(JOBS_DIR, `${projectId}_manifest.json`);
  const payload = JSON.stringify(manifest, null, 2);
  fs.writeFileSync(localPath, payload, "utf8");

  if (s3Client && s3Mods && R2_BUCKET) {
    try {
      await s3Client.send(
        new s3Mods.PutObjectCommand({
          Bucket: R2_BUCKET,
          Key: `manifests/${projectId}.json`,
          Body: payload,
          ContentType: "application/json",
        })
      );
    } catch {}
  }
}

const safeFile = (dir, name) => path.join(dir, path.basename(name));
const sleep = (ms) => new Promise((r) => setTimeout(r, ms));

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

async function downloadToFile(url, destPath) {
  const res = await fetch(url);
  if (!res.ok) throw new Error(`Download failed: ${res.status}`);
  fs.writeFileSync(destPath, Buffer.from(await res.arrayBuffer()));
}

async function saveAudioAsValidWav(base64Data, mimeType, outBaseName) {
  const rawBuf = Buffer.from(base64Data, "base64");
  const wavFile = `${outBaseName}.wav`;
  const wavPath = path.join(MEDIA_DIR, wavFile);
  if (/wav/i.test(mimeType || "")) {
    fs.writeFileSync(wavPath, rawBuf);
    return wavFile;
  }
  const ext = /mp3|mpeg/i.test(mimeType || "") ? "mp3" : "pcm";
  const tmpPath = path.join(MEDIA_DIR, `${outBaseName}.${ext}`);
  fs.writeFileSync(tmpPath, rawBuf);
  const args =
    ext === "pcm"
      ? ["-y", "-f", "s16le", "-ar", "24000", "-ac", "1", "-i", tmpPath, "-c:a", "pcm_s16le", wavPath]
      : ["-y", "-i", tmpPath, "-ar", "24000", "-ac", "1", "-c:a", "pcm_s16le", wavPath];
  await execFileAsync(ffmpegPath, args);
  fs.unlinkSync(tmpPath);
  return wavFile;
}

async function wavToFormat(wavFile, format) {
  if (format === "wav") return wavFile;
  const outFile = `${path.basename(wavFile, ".wav")}.${format}`;
  await execFileAsync(ffmpegPath, [
    "-y", "-i", path.join(MEDIA_DIR, wavFile), "-c:a", "libmp3lame", "-b:a", "192k", path.join(MEDIA_DIR, outFile),
  ]);
  return outFile;
}

async function generateGeminiAudio(text, voiceName, format = "wav") {
  let delayMs = 20000;
  for (let attempt = 1; attempt <= 3; attempt++) {
    try {
      const res = await ai.models.generateContent({
        model: "gemini-2.5-flash-preview-tts",
        contents: text,
        config: {
          responseModalities: ["AUDIO"],
          speechConfig: { voiceConfig: { prebuiltVoiceConfig: { voiceName } } },
        },
      });
      const part = res.candidates?.[0]?.content?.parts?.find((p) => p.inlineData?.data);
      if (!part?.inlineData?.data) throw new Error("Empty Gemini audio");
      const id = crypto.randomUUID();
      const wavFile = await saveAudioAsValidWav(part.inlineData.data, part.inlineData.mimeType, id);
      return await wavToFormat(wavFile, format);
    } catch (err) {
      const msg = String(err?.message || err);
      const isLimit = msg.includes("429") || /quota|rate|resource_exhausted/i.test(msg);
      if (!isLimit || attempt === 3) throw err;
      await sleep(delayMs);
      delayMs = Math.min(delayMs * 1.5, 65000);
    }
  }
}

async function generateCartesiaAudio(text, voiceId, format = "wav") {
  if (!CARTESIA_API_KEY || !voiceId) throw new Error("Cartesia key or voiceId missing");
  const container = format === "mp3" ? "mp3" : "wav";
  const body =
    container === "wav"
      ? {
          model_id: CARTESIA_MODEL_ID,
          transcript: text,
          voice: { mode: "id", id: voiceId },
          output_format: { container: "wav", encoding: "pcm_s16le", sample_rate: 24000 },
        }
      : {
          model_id: CARTESIA_MODEL_ID,
          transcript: text,
          voice: { mode: "id", id: voiceId },
          output_format: { container: "mp3", sample_rate: 44100, bit_rate: 192000 },
        };

  const res = await fetch("https://api.cartesia.ai/tts/bytes", {
    method: "POST",
    headers: {
      Authorization: `Bearer ${CARTESIA_API_KEY}`,
      "Cartesia-Version": CARTESIA_VERSION,
      "Content-Type": "application/json",
    },
    body: JSON.stringify(body),
  });
  if (!res.ok) throw new Error(`Cartesia ${res.status}: ${await res.text()}`);
  const file = `${crypto.randomUUID()}.${container}`;
  fs.writeFileSync(path.join(MEDIA_DIR, file), Buffer.from(await res.arrayBuffer()));
  return file;
}

async function generateSpekoAudio(text, language = "bn", format = "wav") {
  if (!SPEKO_API_KEY) throw new Error("SPEKO_API_KEY missing");
  const id = crypto.randomUUID();
  const res = await fetch(`${SPEKO_ROUTER_URL}/v1/tts/speech`, {
    method: "POST",
    headers: {
      Authorization: `Bearer ${SPEKO_API_KEY}`,
      "Idempotency-Key": `tts-${id}`,
      "Content-Type": "application/json",
    },
    body: JSON.stringify({
      routing: { mode: "auto", objective: "balanced" },
      input: text,
      language,
      audio: { encoding: format === "mp3" ? "mp3" : "wav" },
    }),
  });
  if (!res.ok) throw new Error(`Speko ${res.status}: ${await res.text()}`);
  const rawPath = path.join(MEDIA_DIR, `${id}_speko_raw`);
  fs.writeFileSync(rawPath, Buffer.from(await res.arrayBuffer()));
  const outFile = `${id}_speko.${format}`;
  const outPath = path.join(MEDIA_DIR, outFile);
  const args =
    format === "mp3"
      ? ["-y", "-i", rawPath, "-c:a", "libmp3lame", "-b:a", "192k", outPath]
      : ["-y", "-i", rawPath, "-ar", "24000", "-ac", "1", "-c:a", "pcm_s16le", outPath];
  await execFileAsync(ffmpegPath, args);
  fs.unlinkSync(rawPath);
  return outFile;
}

async function synthLineWithFallback(line, provider, gMap, cMap) {
  const gVoice = line.voiceName || resolveGeminiVoice(line.speaker, gMap);
  const cVoice = resolveCartesiaVoice(line.speaker, line.cartesiaVoiceId, cMap);
  const attempts =
    provider === "cartesia"
      ? [() => generateCartesiaAudio(line.text, cVoice, "wav")]
      : provider === "speko"
        ? [() => generateSpekoAudio(line.text, "bn", "wav")]
        : provider === "gemini"
          ? [() => generateGeminiAudio(line.text, gVoice, "wav")]
          : [
              () => generateCartesiaAudio(line.text, cVoice, "wav"),
              () => generateGeminiAudio(line.text, gVoice, "wav"),
              () => generateSpekoAudio(line.text, "bn", "wav"),
            ];
  let lastErr;
  for (const fn of attempts) {
    try { return await fn(); } catch (e) { lastErr = e; }
  }
  throw lastErr;
}

function formatSrtTime(sec) {
  const ms = Math.max(0, Math.round(sec * 1000));
  const h = String(Math.floor(ms / 3600000)).padStart(2, "0");
  const m = String(Math.floor((ms % 3600000) / 60000)).padStart(2, "0");
  const s = String(Math.floor((ms % 60000) / 1000)).padStart(2, "0");
  const rem = String(ms % 1000).padStart(3, "0");
  return `${h}:${m}:${s},${rem}`;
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

const app = express();
app.use(express.json({ limit: "25mb" }));
app.use("/media", express.static(MEDIA_DIR));
app.use("/audio", express.static(MEDIA_DIR));
app.use("/voices", express.static(VOICE_DIR));

app.use("/mcp", (req, res, next) => {
  if (!MCP_BEARER_TOKEN) return next();
  if (req.headers.authorization !== `Bearer ${MCP_BEARER_TOKEN}`) return res.status(401).json({ error: "Unauthorized" });
  next();
});

function buildServer() {
  const server = new McpServer({ name: "bangla-dubbing-studio-mcp", version: "3.4.0" });

  server.registerTool(
    "plan_long_video_chunks",
    {
      description: "Plan 2-hour video chunks and optionally slice one chunk in /tmp/media.",
      inputSchema: {
        projectId: z.string().min(1),
        totalDurationSec: z.number().int().min(180).max(14400).default(7200),
        chunkSec: z.number().int().min(30).max(600).default(120),
        videoFile: z.string().optional(),
        sliceIndex: z.number().int().min(0).optional(),
      },
    },
    async ({ projectId, totalDurationSec, chunkSec, videoFile, sliceIndex }) => {
      const chunks = [];
      for (let i = 0, start = 0; start < totalDurationSec; i++, start += chunkSec) {
        chunks.push({ index: i, startSec: start, durationSec: Math.min(chunkSec, totalDurationSec - start) });
      }
      let sliced = null;
      if (videoFile && typeof sliceIndex === "number" && chunks[sliceIndex]) {
        const ch = chunks[sliceIndex];
        const outFile = `${projectId}_chunk_${String(ch.index).padStart(3, "0")}.mp4`;
        await execFileAsync(ffmpegPath, [
          "-y", "-ss", String(ch.startSec), "-t", String(ch.durationSec),
          "-i", safeFile(MEDIA_DIR, videoFile), "-c", "copy", path.join(MEDIA_DIR, outFile),
        ]);
        sliced = { file: outFile, url: await publishMediaFile(outFile) };
      }
      return { content: [{ type: "text", text: JSON.stringify({ projectId, totalChunks: chunks.length, sliced }, null, 2) }] };
    }
  );

  server.registerTool(
    "dub_long_video_chunk",
    {
      description: "Dub one chunk with multi-speaker voices, normalize -16 LUFS, build SRT, and save R2 manifest.",
      inputSchema: {
        projectId: z.string().min(1),
        chunkIndex: z.number().int().min(0),
        lines: z.array(z.object({
          speaker: z.string().min(1),
          text: z.string().min(1).max(1500),
          voiceName: z.string().optional(),
          cartesiaVoiceId: z.string().optional(),
          pauseAfterSec: z.number().min(0).max(3).optional().default(0.2),
        })).min(1).max(25),
        provider: z.enum(["auto", "cartesia", "gemini", "speko"]).optional().default("auto"),
        geminiVoiceMap: z.record(z.string(), z.string()).optional(),
        cartesiaVoiceMap: z.record(z.string(), z.string()).optional(),
        chunkVideoFile: z.string().optional(),
        bgVolume: z.number().min(0).max(1).optional().default(0.14),
      },
    },
    async ({ projectId, chunkIndex, lines, provider, geminiVoiceMap, cartesiaVoiceMap, chunkVideoFile, bgVolume }) => {
      const manifest = await loadManifestR2(projectId);
      const tag = `${projectId}_c${String(chunkIndex).padStart(3, "0")}`;
      const segPaths = [];
      const srtBlocks = [];
      let cursor = 0;

      for (let i = 0; i < lines.length; i++) {
        const line = lines[i];
        const rawFile = await synthLineWithFallback(line, provider, geminiVoiceMap, cartesiaVoiceMap);
        const normPath = path.join(MEDIA_DIR, `${tag}_l${i}.wav`);
        await execFileAsync(ffmpegPath, [
          "-y", "-i", path.join(MEDIA_DIR, rawFile),
          "-af", `loudnorm=I=-16:TP=-1.5:LRA=11,apad=pad_dur=${line.pauseAfterSec}`,
          "-ar", "24000", "-ac", "1", "-c:a", "pcm_s16le", normPath,
        ]);
        const dur = await probeDurationSec(normPath);
        srtBlocks.push(`${i + 1}\n${formatSrtTime(cursor)} --> ${formatSrtTime(cursor + dur)}\n[${line.speaker}] ${line.text}\n`);
        cursor += dur;
        segPaths.push(normPath);
      }

      const listPath = path.join(MEDIA_DIR, `${tag}_concat.txt`);
      fs.writeFileSync(listPath, segPaths.map((p) => `file '${p}'`).join("\n"));

      const audioFile = `${tag}_dub.mp3`;
      const audioPath = path.join(MEDIA_DIR, audioFile);
      await execFileAsync(ffmpegPath, ["-y", "-f", "concat", "-safe", "0", "-i", listPath, "-c:a", "libmp3lame", "-b:a", "192k", audioPath]);

      const srtFile = `${tag}_dub.srt`;
      fs.writeFileSync(path.join(MEDIA_DIR, srtFile), srtBlocks.join("\n"), "utf8");

      let videoUrl = null;
      let videoFile = null;
      if (chunkVideoFile) {
        videoFile = `${tag}_dubbed.mp4`;
        await execFileAsync(ffmpegPath, [
          "-y", "-i", safeFile(MEDIA_DIR, chunkVideoFile), "-i", audioPath,
          "-filter_complex", `[0:a]volume=${bgVolume}[bg];[1:a]volume=1.35[dub];[bg][dub]amix=inputs=2:duration=first[aout]`,
          "-map", "0:v:0", "-map", "[aout]", "-c:v", "copy", "-c:a", "aac", "-shortest", path.join(MEDIA_DIR, videoFile),
        ]);
        videoUrl = await publishMediaFile(videoFile);
      }

      const audioUrl = await publishMediaFile(audioFile);
      const srtUrl = await publishMediaFile(srtFile);

      manifest.chunks[chunkIndex] = { audioFile, audioUrl, srtFile, srtUrl, videoFile, videoUrl, doneAt: new Date().toISOString() };
      await saveManifestR2(projectId, manifest);

      return { content: [{ type: "text", text: JSON.stringify(manifest.chunks[chunkIndex], null, 2) }] };
    }
  );

  server.registerTool(
    "long_video_status",
    {
      description: "Check completed and missing chunks from R2/local manifest.",
      inputSchema: { projectId: z.string().min(1), totalChunks: z.number().int().min(1) },
    },
    async ({ projectId, totalChunks }) => {
      const manifest = await loadManifestR2(projectId);
      const done = Object.keys(manifest.chunks).map(Number).sort((a, b) => a - b);
      const missing = [];
      for (let i = 0; i < totalChunks; i++) if (!done.includes(i)) missing.push(i);
      return { content: [{ type: "text", text: JSON.stringify({ projectId, doneCount: done.length, totalChunks, missingPreview: missing.slice(0, 25) }) }] };
    }
  );

  server.registerTool(
    "notify_webhook",
    {
      description: "Send final media URL and summary to WEBHOOK_URL.",
      inputSchema: { title: z.string().min(1), url: z.string().url(), notes: z.string().optional().default("") },
    },
    async ({ title, url, notes }) => {
      if (!WEBHOOK_URL) return { content: [{ type: "text", text: "WEBHOOK_URL not configured." }] };
      const res = await fetch(WEBHOOK_URL, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ content: `**${title}**\n${url}\n${notes}`.trim() }),
      });
      return { content: [{ type: "text", text: `Webhook status: ${res.status}` }] };
    }
  );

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

app.listen(PORT, () => console.error(`MCP listening on ${PUBLIC_BASE_URL}/mcp`));
