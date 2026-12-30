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

const OPENMONTAGE_API_URL = (process.env.OPENMONTAGE_API_URL || "").replace(/\/$/, "");
const OPENMONTAGE_API_KEY = process.env.OPENMONTAGE_API_KEY || "";

const WEBHOOK_URL = process.env.WEBHOOK_URL || "";
const REMOTE_VIDEO_WORKER_URL = (process.env.REMOTE_VIDEO_WORKER_URL || "").replace(/\/$/, "");
const REMOTE_VIDEO_WORKER_SECRET = process.env.REMOTE_VIDEO_WORKER_SECRET || "";

const SUPABASE_URL = (process.env.SUPABASE_URL || "").replace(/\/$/, "");
const SUPABASE_SERVICE_ROLE_KEY = process.env.SUPABASE_SERVICE_ROLE_KEY || "";
const SUPABASE_BUCKET = process.env.SUPABASE_BUCKET || "bangla-dub-vault";

const MEDIA_DIR = path.resolve("/tmp/media");
const JOBS_DIR = path.resolve("/tmp/jobs");
fs.mkdirSync(MEDIA_DIR, { recursive: true });
fs.mkdirSync(JOBS_DIR, { recursive: true });

const ai = new GoogleGenAI({ apiKey: process.env.GEMINI_API_KEY });

const GEMINI_VOICES = [
  "Achernar",
  "Achird",
  "Algenib",
  "Algieba",
  "Alnilam",
  "Aoede",
  "Autonoe",
  "Callirrhoe",
  "Charon",
  "Despina",
  "Enceladus",
  "Erinome",
  "Fenrir",
  "Gacrux",
  "Iapetus",
  "Kore",
  "Laomedeia",
  "Leda",
  "Orus",
  "Pulcherrima",
  "Puck",
  "Rasalgethi",
  "Sadachbia",
  "Sadaltager",
  "Schedar",
  "Sulafat",
  "Umbriel",
  "Vindemiatrix",
  "Zephyr",
  "Zubenelgenubi",
];

const DEFAULT_GEMINI_VOICES = {
  narrator: "Charon",
  shah: "Fenrir",
  khalid: "Orus",
  commander: "Puck",
  commanders: "Puck",
};

const safeFile = (dir, name) => path.join(dir, path.basename(name));
const sleep = (ms) => new Promise((r) => setTimeout(r, ms));
const removeIfExists = (p) => {
  try {
    if (p && fs.existsSync(p)) fs.unlinkSync(p);
  } catch {}
};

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
  if (!res.ok) {
    throw new Error(`Supabase upload failed (${res.status}): ${await res.text()}`);
  }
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
    try {
      await uploadBufferToSupabase(`manifests/${projectId}.json`, Buffer.from(payload, "utf8"), "application/json");
    } catch {}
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
    if (ch.audioUrl) {
      audioTrack.push({ chunkIndex: ch.index, fileName: ch.audioFile, url: ch.audioUrl, role: "bangla_dub_voice" });
    }
    if (ch.srtUrl) {
      subtitleTrack.push({ chunkIndex: ch.index, fileName: ch.srtFile, url: ch.srtUrl, language: "bn" });
    }
    if (ch.videoUrl) {
      videoTrack.push({ chunkIndex: ch.index, fileName: ch.videoFile, url: ch.videoUrl });
    }
  }

  return {
    schema: "openmontage-timeline/v1",
    projectId,
    generatedAt: new Date().toISOString(),
    sourceVideoUrl: options.sourceVideoUrl || null,
    backgroundMusicUrl: options.backgroundMusicUrl || null,
    logoBlur: options.logoBlur || null,
    titleOverlay: options.titleOverlay || null,
    tracks: { video: videoTrack, audio: audioTrack, subtitles: subtitleTrack },
    chunkCount: sortedChunks.length,
  };
}

async function forwardToWorker(action, payload) {
  if (!REMOTE_VIDEO_WORKER_URL) return null;
  const headers = { "Content-Type": "application/json" };
  if (REMOTE_VIDEO_WORKER_SECRET) headers.Authorization = `Bearer ${REMOTE_VIDEO_WORKER_SECRET}`;
  const res = await fetch(`${REMOTE_VIDEO_WORKER_URL}/job`, {
    method: "POST",
    headers,
    body: JSON.stringify({ action, payload }),
  });
  const text = await res.text();
  if (!res.ok) throw new Error(`Remote worker ${res.status}: ${text}`);
  return text;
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
  for (const [k, v] of Object.entries(customMap)) {
    if (k.toLowerCase() === key && v && GEMINI_VOICES.includes(v)) return v;
  }
  for (const [k, v] of Object.entries(DEFAULT_GEMINI_VOICES)) {
    if (key.includes(k) && GEMINI_VOICES.includes(v)) return v;
  }
  return GEMINI_VOICES.includes(fallback) ? fallback : "Kore";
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
        config: {
          responseModalities: ["AUDIO"],
          speechConfig: { voiceConfig: { prebuiltVoiceConfig: { voiceName } } },
        },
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

async function synthLineWithGemini(line, gMap) {
  const candidate = line.voiceName || resolveGeminiVoice(line.speaker, gMap);
  const voiceName = GEMINI_VOICES.includes(candidate) ? candidate : "Kore";
  return generateGeminiAudio(line.text, voiceName);
}

function formatSrtTime(sec) {
  const ms = Math.max(0, Math.round(sec * 1000));
  return `${String(Math.floor(ms / 3600000)).padStart(2, "0")}:${String(
    Math.floor((ms % 3600000) / 60000)
  ).padStart(2, "0")}:${String(Math.floor((ms % 60000) / 1000)).padStart(2, "0")},${String(ms % 1000).padStart(3, "0")}`;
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

async function notifyWebhook(payload) {
  if (!WEBHOOK_URL) return;
  try {
    await fetch(WEBHOOK_URL, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
    });
  } catch {}
}

const app = express();
app.use(express.json({ limit: "25mb" }));
app.use("/media", express.static(MEDIA_DIR));

app.get("/health", (_req, res) => {
  res.json({
    ok: true,
    version: "3.9.0-gemini-all-voices",
    supabaseConfigured: hasSupabaseStorage(),
    remoteWorkerConfigured: Boolean(REMOTE_VIDEO_WORKER_URL),
    openMontageConfigured: Boolean(OPENMONTAGE_API_URL),
    providers: {
      gemini: Boolean(process.env.GEMINI_API_KEY),
    },
    voiceCount: GEMINI_VOICES.length,
    voices: GEMINI_VOICES,
  });
});

app.use("/mcp", (req, res, next) => {
  if (!MCP_BEARER_TOKEN) return next();
  if (req.headers.authorization !== `Bearer ${MCP_BEARER_TOKEN}`) {
    return res.status(401).json({ error: "Unauthorized" });
  }
  next();
});

function buildServer() {
  const server = new McpServer({ name: "bangla-dubbing-studio-mcp", version: "3.9.0" });

  server.registerTool(
    "plan_long_video_chunks",
    {
      description: "Plan video chunks (default 600s = 10 min).",
      inputSchema: {
        projectId: z.string().min(1),
        totalDurationSec: z.number().int().min(60).max(14400).default(2933),
        chunkSec: z.number().int().min(30).max(1800).default(600),
      },
    },
    async ({ projectId, totalDurationSec, chunkSec }) => {
      const chunks = [];
      for (let i = 0, start = 0; start < totalDurationSec; i++, start += chunkSec) {
        chunks.push({ index: i, startSec: start, durationSec: Math.min(chunkSec, totalDurationSec - start) });
      }
      return {
        content: [
          {
            type: "text",
            text: JSON.stringify({ projectId, provider: "gemini", totalChunks: chunks.length, chunks }, null, 2),
          },
        ],
      };
    }
  );

  server.registerTool(
    "dub_long_video_chunk",
    {
      description: "Generate multi-speaker Bangla audio (-16 LUFS) + SRT + Supabase manifest using Gemini.",
      inputSchema: {
        projectId: z.string().min(1),
        chunkIndex: z.number().int().min(0),
        lines: z
          .array(
            z.object({
              speaker: z.string().min(1),
              text: z.string().min(1).max(1500),
              voiceName: z.string().optional(),
              pauseAfterSec: z.number().min(0).max(3).optional().default(0.2),
            })
          )
          .min(1)
          .max(40),
        geminiVoiceMap: z.record(z.string(), z.string()).optional(),
      },
    },
    async ({ projectId, chunkIndex, lines, geminiVoiceMap }) => {
      const gMap = geminiVoiceMap || {};
      const manifest = await loadManifest(projectId);
      const segments = [];
      const tempSilFiles = [];
      let cursorSec = 0;
      const srtEntries = [];

      for (let i = 0; i < lines.length; i++) {
        const line = lines[i];
        const wavFile = await synthLineWithGemini(line, gMap);
        const wavPath = path.join(MEDIA_DIR, wavFile);
        const dur = await probeDurationSec(wavPath);
        const startSec = cursorSec;
        const endSec = startSec + dur;
        segments.push({ wavFile, dur, pauseAfterSec: line.pauseAfterSec ?? 0.2 });
        srtEntries.push(`${i + 1}\n${formatSrtTime(startSec)} --> ${formatSrtTime(endSec)}\n${line.text}\n`);
        cursorSec = endSec + (line.pauseAfterSec ?? 0.2);
      }

      const baseName = `${projectId}_c${String(chunkIndex).padStart(3, "0")}`;
      const srtFile = `${baseName}.srt`;
      fs.writeFileSync(path.join(MEDIA_DIR, srtFile), srtEntries.join("\n"), "utf8");

      const listPath = path.join(JOBS_DIR, `${baseName}_concat.txt`);
      const concatLines = [];
      for (const seg of segments) {
        concatLines.push(`file '${path.join(MEDIA_DIR, seg.wavFile)}'`);
        if (seg.pauseAfterSec > 0) {
          const silFile = path.join(JOBS_DIR, `${crypto.randomUUID()}_sil.wav`);
          await execFileAsync(ffmpegPath, [
            "-y",
            "-f",
            "lavfi",
            "-i",
            "anullsrc=r=24000:cl=mono",
            "-t",
            String(seg.pauseAfterSec),
            "-c:a",
            "pcm_s16le",
            silFile,
          ]);
          tempSilFiles.push(silFile);
          concatLines.push(`file '${silFile}'`);
        }
      }
      fs.writeFileSync(listPath, concatLines.join("\n"), "utf8");

      const audioFile = `${baseName}_dub.wav`;
      const audioPath = path.join(MEDIA_DIR, audioFile);
      await execFileAsync(ffmpegPath, [
        "-y",
        "-f",
        "concat",
        "-safe",
        "0",
        "-i",
        listPath,
        "-af",
        "loudnorm=I=-16:TP=-1.5:LRA=11",
        "-ar",
        "24000",
        "-ac",
        "1",
        audioPath,
      ]);

      for (const seg of segments) removeIfExists(path.join(MEDIA_DIR, seg.wavFile));
      for (const sil of tempSilFiles) removeIfExists(sil);
      removeIfExists(listPath);

      const audioUrl = await publishMediaFile(audioFile);
      const srtUrl = await publishMediaFile(srtFile);

      manifest.chunks[chunkIndex] = {
        ...(manifest.chunks[chunkIndex] || {}),
        provider: "gemini",
        audioFile,
        audioUrl,
        srtFile,
        srtUrl,
        updatedAt: new Date().toISOString(),
      };
      await saveManifest(projectId, manifest);
      await notifyWebhook({ event: "chunk_dubbed", projectId, chunkIndex, audioUrl, srtUrl });

      return {
        content: [
          {
            type: "text",
            text: JSON.stringify({ projectId, chunkIndex, provider: "gemini", audioFile, audioUrl, srtFile, srtUrl }, null, 2),
          },
        ],
      };
    }
  );

  server.registerTool(
    "sync_openmontage_manifest",
    {
      description: "Build and sync OpenMontage timeline JSON to Supabase and optional API/worker.",
      inputSchema: {
        projectId: z.string().min(1),
        sourceVideoUrl: z.string().optional(),
        backgroundMusicUrl: z.string().optional(),
        titleOverlay: z
          .object({
            text: z.string(),
            startSec: z.number().default(0),
            endSec: z.number().default(15),
          })
          .optional(),
        forwardToWorkerIfMissing: z.boolean().optional().default(false),
      },
    },
    async ({ projectId, sourceVideoUrl, backgroundMusicUrl, titleOverlay, forwardToWorkerIfMissing }) => {
      const manifest = await loadManifest(projectId);
      const timeline = buildOpenMontageTimeline(projectId, manifest, {
        sourceVideoUrl,
        backgroundMusicUrl,
        titleOverlay,
      });
      const result = await syncWithOpenMontage(timeline, { forwardToWorkerIfMissing });
      return { content: [{ type: "text", text: JSON.stringify(result, null, 2) }] };
    }
  );

  return server;
}

app.post("/mcp", async (req, res) => {
  const transport = new StreamableHTTPServerTransport({ sessionIdGenerator: undefined });
  const server = buildServer();
  res.on("close", () => {
    transport.close();
    server.close();
  });
  await server.connect(transport);
  await transport.handleRequest(req, res, req.body);
});

app.listen(PORT, () => {
  console.log(`MCP server listening on :${PORT} (gemini-all-voices)`);
});
