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

const MEDIA_DIR = path.resolve("/tmp/media");
const VOICE_DIR = path.resolve("/tmp/voices");
fs.mkdirSync(MEDIA_DIR, { recursive: true });
fs.mkdirSync(VOICE_DIR, { recursive: true });

const ai = new GoogleGenAI({ apiKey: process.env.GEMINI_API_KEY });
const VOICES = ["Puck", "Charon", "Kore", "Fenrir", "Aoede", "Leda", "Orus", "Zephyr"];

const DEFAULT_SPEAKER_VOICES = {
  narrator: "Charon",
  shah: "Fenrir",
  khalid: "Orus",
  commander: "Puck",
  commanders: "Puck",
};

const safeFile = (dir, name) => path.join(dir, path.basename(name));
const urlFor = (route, file) => `${PUBLIC_BASE_URL}/${route}/${file}`;

function resolveVoice(speaker, customMap = {}, fallback = "Kore") {
  const key = (speaker || "").trim().toLowerCase();
  for (const [k, v] of Object.entries(customMap)) {
    if (k.toLowerCase() === key && v) return v;
  }
  for (const [k, v] of Object.entries(DEFAULT_SPEAKER_VOICES)) {
    if (key.includes(k)) return v;
  }
  return fallback;
}

async function downloadToFile(url, destPath) {
  const res = await fetch(url);
  if (!res.ok) throw new Error(`Download failed: ${res.status}`);
  const buf = Buffer.from(await res.arrayBuffer());
  fs.writeFileSync(destPath, buf);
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
  const wavPath = path.join(MEDIA_DIR, wavFile);
  if (format === "wav") return wavFile;
  const outFile = `${path.basename(wavFile, ".wav")}.${format}`;
  await execFileAsync(ffmpegPath, [
    "-y",
    "-i",
    wavPath,
    "-c:a",
    "libmp3lame",
    "-b:a",
    "192k",
    path.join(MEDIA_DIR, outFile),
  ]);
  return outFile;
}

const app = express();
app.use(express.json({ limit: "25mb" }));
app.use("/media", express.static(MEDIA_DIR));
app.use("/audio", express.static(MEDIA_DIR));
app.use("/voices", express.static(VOICE_DIR));

app.use("/mcp", (req, res, next) => {
  if (!MCP_BEARER_TOKEN) return next();
  if (req.headers.authorization !== `Bearer ${MCP_BEARER_TOKEN}`) {
    return res.status(401).json({ error: "Unauthorized" });
  }
  next();
});

function buildServer() {
  const server = new McpServer({ name: "ai-studio-media-mcp", version: "3.2.0" });

  // 1. Text / Script Generation
  server.registerTool(
    "gemini_generate",
    {
      description: "Generate text, scripts, or JSON dialogue batches with Gemini.",
      inputSchema: {
        prompt: z.string().min(1).max(8000),
        model: z.string().optional().default("gemini-2.5-flash"),
        systemInstruction: z.string().optional(),
      },
    },
    async ({ prompt, model, systemInstruction }) => {
      const res = await ai.models.generateContent({
        model,
        contents: prompt,
        config: systemInstruction ? { systemInstruction } : undefined,
      });
      return { content: [{ type: "text", text: res.text || "" }] };
    }
  );

  // 2. Web Search
  server.registerTool(
    "gemini_web_search",
    {
      description: "Search the live web with Google Search grounding.",
      inputSchema: { query: z.string().min(1).max(1000) },
    },
    async ({ query }) => {
      const res = await ai.models.generateContent({
        model: "gemini-2.5-flash",
        contents: query,
        config: { tools: [{ googleSearch: {} }] },
      });
      const sources = (res.candidates?.[0]?.groundingMetadata?.groundingChunks || [])
        .map((c) => c.web?.uri)
        .filter(Boolean)
        .slice(0, 5);
      return {
        content: [{ type: "text", text: `${res.text || ""}\n${sources.join("\n")}`.trim() }],
      };
    }
  );

  // 3. Image Generation
  server.registerTool(
    "generate_image",
    {
      description: "Generate an image with Imagen and return a public URL.",
      inputSchema: {
        prompt: z.string().min(1).max(2000),
        aspectRatio: z.enum(["1:1", "3:4", "4:3", "9:16", "16:9"]).optional().default("1:1"),
      },
    },
    async ({ prompt, aspectRatio }) => {
      const res = await ai.models.generateImages({
        model: "imagen-3.0-generate-002",
        prompt,
        config: { numberOfImages: 1, outputMimeType: "image/png", aspectRatio },
      });
      const b64 = res.generatedImages?.[0]?.image?.imageBytes;
      if (!b64) return { content: [{ type: "text", text: "ছবি তৈরি হয়নি।" }], isError: true };
      const file = `${crypto.randomUUID()}.png`;
      fs.writeFileSync(path.join(MEDIA_DIR, file), Buffer.from(b64, "base64"));
      return { content: [{ type: "text", text: urlFor("media", file) }] };
    }
  );

  // 4. Valid WAV/MP3 TTS
  server.registerTool(
    "generate_tts",
    {
      description: "Generate valid WAV or MP3 speech audio with proper headers.",
      inputSchema: {
        text: z.string().min(1).max(3000),
        voiceName: z.string().optional().default("Puck"),
        format: z.enum(["mp3", "wav"]).optional().default("mp3"),
      },
    },
    async ({ text, voiceName, format }) => {
      const res = await ai.models.generateContent({
        model: "gemini-2.5-flash-preview-tts",
        contents: text,
        config: {
          responseModalities: ["AUDIO"],
          speechConfig: { voiceConfig: { prebuiltVoiceConfig: { voiceName } } },
        },
      });
      const part = res.candidates?.[0]?.content?.parts?.find((p) => p.inlineData?.data);
      if (!part?.inlineData?.data) return { content: [{ type: "text", text: "অডিও হয়নি।" }], isError: true };

      const id = crypto.randomUUID();
      const wavFile = await saveAudioAsValidWav(part.inlineData.data, part.inlineData.mimeType, id);
      const outFile = await wavToFormat(wavFile, format);
      return { content: [{ type: "text", text: urlFor("media", outFile) }] };
    }
  );

  // 5. Upload Base64 Media Directly (No external upload site needed)
  server.registerTool(
    "upload_media_base64",
    {
      description: "Save a base64-encoded audio, video, image, or SRT file into /tmp/media.",
      inputSchema: {
        filename: z.string().min(1).max(120),
        base64Data: z.string().min(1),
      },
    },
    async ({ filename, base64Data }) => {
      const safeName = `${crypto.randomUUID().slice(0, 8)}_${path.basename(filename).replace(/[^a-zA-Z0-9._-]/g, "_")}`;
      const cleaned = base64Data.replace(/^data:[^;]+;base64,/, "");
      fs.writeFileSync(path.join(MEDIA_DIR, safeName), Buffer.from(cleaned, "base64"));
      return { content: [{ type: "text", text: JSON.stringify({ file: safeName, url: urlFor("media", safeName) }) }] };
    }
  );

  // 6. Multi-Speaker Bangla Dubbing (Narrator, Shah, Khalid, Commanders)
  server.registerTool(
    "multi_speaker_dub",
    {
      description: "Auto-dub dialogue lines with separate voices per speaker into valid WAV/MP3 (and optional video mix).",
      inputSchema: {
        lines: z
          .array(
            z.object({
              speaker: z.string().min(1),
              text: z.string().min(1).max(1500),
              voiceName: z.string().optional(),
              pauseAfterSec: z.number().min(0).max(3).optional().default(0.25),
            })
          )
          .min(1)
          .max(35),
        speakerVoiceMap: z.record(z.string(), z.string()).optional(),
        outputFormat: z.enum(["mp3", "wav"]).optional().default("mp3"),
        videoUrlOrFile: z.string().optional(),
        keepBgVolume: z.number().min(0).max(1).optional().default(0.15),
      },
    },
    async ({ lines, speakerVoiceMap, outputFormat, videoUrlOrFile, keepBgVolume }) => {
      const batchId = crypto.randomUUID();
      const segPaths = [];

      for (let i = 0; i < lines.length; i++) {
        const line = lines[i];
        const voiceName = line.voiceName || resolveVoice(line.speaker, speakerVoiceMap);

        const ttsRes = await ai.models.generateContent({
          model: "gemini-2.5-flash-preview-tts",
          contents: line.text,
          config: {
            responseModalities: ["AUDIO"],
            speechConfig: { voiceConfig: { prebuiltVoiceConfig: { voiceName } } },
          },
        });
        const part = ttsRes.candidates?.[0]?.content?.parts?.find((p) => p.inlineData?.data);
        if (!part?.inlineData?.data) {
          return { content: [{ type: "text", text: `লাইন ${i + 1} (${line.speaker}) এর অডিও হয়নি।` }], isError: true };
        }

        const wavFile = await saveAudioAsValidWav(part.inlineData.data, part.inlineData.mimeType, `${batchId}_s${i}`);
        const paddedFile = `${batchId}_p${i}.wav`;
        const paddedPath = path.join(MEDIA_DIR, paddedFile);

        await execFileAsync(ffmpegPath, [
          "-y",
          "-i",
          path.join(MEDIA_DIR, wavFile),
          "-af",
          `apad=pad_dur=${line.pauseAfterSec},loudnorm=I=-16:TP=-1.5:LRA=11`,
          "-ar",
          "24000",
          "-ac",
          "1",
          "-c:a",
          "pcm_s16le",
          paddedPath,
        ]);
        segPaths.push(paddedPath);
      }

      const listPath = path.join(MEDIA_DIR, `${batchId}_concat.txt`);
      fs.writeFileSync(listPath, segPaths.map((p) => `file '${p}'`).join("\n"));

      const mergedWav = `${batchId}_multi_dub.wav`;
      const mergedWavPath = path.join(MEDIA_DIR, mergedWav);
      await execFileAsync(ffmpegPath, [
        "-y",
        "-f",
        "concat",
        "-safe",
        "0",
        "-i",
        listPath,
        "-ar",
        "24000",
        "-ac",
        "1",
        "-c:a",
        "pcm_s16le",
        mergedWavPath,
      ]);

      if (!videoUrlOrFile) {
        const outAudioFile = await wavToFormat(mergedWav, outputFormat);
        return {
          content: [
            {
              type: "text",
              text: JSON.stringify({
                file: outAudioFile,
                url: urlFor("media", outAudioFile),
                linesProcessed: lines.length,
              }),
            },
          ],
        };
      }

      const videoPath = path.join(MEDIA_DIR, `${batchId}_in.mp4`);
      if (/^https?:\/\//i.test(videoUrlOrFile)) {
        await downloadToFile(videoUrlOrFile, videoPath);
      } else {
        fs.copyFileSync(safeFile(MEDIA_DIR, videoUrlOrFile), videoPath);
      }

      const outVideoFile = `${batchId}_dubbed.mp4`;
      const outVideoPath = path.join(MEDIA_DIR, outVideoFile);
      await execFileAsync(ffmpegPath, [
        "-y",
        "-i",
        videoPath,
        "-i",
        mergedWavPath,
        "-filter_complex",
        `[0:a]volume=${keepBgVolume}[bg];[1:a]volume=1.35[dub];[bg][dub]amix=inputs=2:duration=first[aout]`,
        "-map",
        "0:v:0",
        "-map",
        "[aout]",
        "-c:v",
        "copy",
        "-c:a",
        "aac",
        "-shortest",
        outVideoPath,
      ]);

      return {
        content: [
          {
            type: "text",
            text: JSON.stringify({
              file: outVideoFile,
              url: urlFor("media", outVideoFile),
              audioUrl: urlFor("media", mergedWav),
              linesProcessed: lines.length,
            }),
          },
        ],
      };
    }
  );

  // 7. Audio Concat (Stitch batches automatically)
  server.registerTool(
    "audio_concat",
    {
      description: "Stitch multiple audio files in /tmp/media into one MP3 or WAV.",
      inputSchema: {
        files: z.array(z.string().min(1)).min(2).max(20),
        outputFormat: z.enum(["mp3", "wav"]).optional().default("mp3"),
      },
    },
    async ({ files, outputFormat }) => {
      const id = crypto.randomUUID();
      const listPath = path.join(MEDIA_DIR, `${id}.txt`);
      fs.writeFileSync(listPath, files.map((f) => `file '${safeFile(MEDIA_DIR, f)}'`).join("\n"));
      const wavFile = `${id}_stitched.wav`;
      await execFileAsync(ffmpegPath, [
        "-y",
        "-f",
        "concat",
        "-safe",
        "0",
        "-i",
        listPath,
        "-ar",
        "24000",
        "-ac",
        "1",
        "-c:a",
        "pcm_s16le",
        path.join(MEDIA_DIR, wavFile),
      ]);
      const outFile = await wavToFormat(wavFile, outputFormat);
      return { content: [{ type: "text", text: urlFor("media", outFile) }] };
    }
  );

  // 8. Audio Mix
  server.registerTool(
    "audio_mix",
    {
      description: "Mix two audio files in /tmp/media with volume control.",
      inputSchema: {
        primaryFile: z.string().min(1),
        bgmFile: z.string().min(1),
        bgmVolume: z.number().min(0).max(1).optional().default(0.2),
      },
    },
    async ({ primaryFile, bgmFile, bgmVolume }) => {
      const outFile = `${crypto.randomUUID()}_mix.mp3`;
      await execFileAsync(ffmpegPath, [
        "-y",
        "-i",
        safeFile(MEDIA_DIR, primaryFile),
        "-i",
        safeFile(MEDIA_DIR, bgmFile),
        "-filter_complex",
        `[1:a]volume=${bgmVolume}[bgm];[0:a][bgm]amix=inputs=2:duration=first[aout]`,
        "-map",
        "[aout]",
        "-c:a",
        "libmp3lame",
        path.join(MEDIA_DIR, outFile),
      ]);
      return { content: [{ type: "text", text: urlFor("media", outFile) }] };
    }
  );

  // 9. Video Trim & Resize
  server.registerTool(
    "video_edit",
    {
      description: "Trim and resize a video file in /tmp/media.",
      inputSchema: {
        videoFile: z.string().min(1),
        startSec: z.number().min(0).optional().default(0),
        durationSec: z.number().min(1).max(120).optional().default(15),
        width: z.number().int().optional().default(1080),
        height: z.number().int().optional().default(1920),
      },
    },
    async ({ videoFile, startSec, durationSec, width, height }) => {
      const outFile = `${crypto.randomUUID()}_cut.mp4`;
      await execFileAsync(ffmpegPath, [
        "-y",
        "-ss",
        String(startSec),
        "-t",
        String(durationSec),
        "-i",
        safeFile(MEDIA_DIR, videoFile),
        "-vf",
        `scale=${width}:${height}:force_original_aspect_ratio=decrease,pad=${width}:${height}:(ow-iw)/2:(oh-ih)/2`,
        "-c:v",
        "libx264",
        "-preset",
        "ultrafast",
        "-c:a",
        "aac",
        path.join(MEDIA_DIR, outFile),
      ]);
      return { content: [{ type: "text", text: urlFor("media", outFile) }] };
    }
  );

  // 10. Video Concat
  server.registerTool(
    "video_concat",
    {
      description: "Concatenate multiple video filenames in /tmp/media.",
      inputSchema: { files: z.array(z.string().min(1)).min(2).max(15) },
    },
    async ({ files }) => {
      const id = crypto.randomUUID();
      const listPath = path.join(MEDIA_DIR, `${id}.txt`);
      fs.writeFileSync(listPath, files.map((f) => `file '${safeFile(MEDIA_DIR, f)}'`).join("\n"));
      const outFile = `${id}_merged.mp4`;
      await execFileAsync(ffmpegPath, [
        "-y",
        "-f",
        "concat",
        "-safe",
        "0",
        "-i",
        listPath,
        "-c",
        "copy",
        path.join(MEDIA_DIR, outFile),
      ]);
      return { content: [{ type: "text", text: urlFor("media", outFile) }] };
    }
  );

  // 11. Burn SRT Subtitles
  server.registerTool(
    "burn_subtitles",
    {
      description: "Burn an SRT subtitle file in /tmp/media onto a video.",
      inputSchema: { videoFile: z.string().min(1), srtFile: z.string().min(1) },
    },
    async ({ videoFile, srtFile }) => {
      const outFile = `${crypto.randomUUID()}_sub.mp4`;
      const srtEscaped = safeFile(MEDIA_DIR, srtFile).replace(/:/g, "\\:");
      await execFileAsync(ffmpegPath, [
        "-y",
        "-i",
        safeFile(MEDIA_DIR, videoFile),
        "-vf",
        `subtitles='${srtEscaped}'`,
        "-c:v",
        "libx264",
        "-preset",
        "ultrafast",
        "-c:a",
        "aac",
        path.join(MEDIA_DIR, outFile),
      ]);
      return { content: [{ type: "text", text: urlFor("media", outFile) }] };
    }
  );

  // 12. Image Resize / Convert
  server.registerTool(
    "image_process",
    {
      description: "Resize or convert an image in /tmp/media.",
      inputSchema: {
        imageFile: z.string().min(1),
        width: z.number().int().optional().default(1024),
        format: z.enum(["png", "jpg", "webp"]).optional().default("jpg"),
      },
    },
    async ({ imageFile, width, format }) => {
      const outFile = `${crypto.randomUUID()}.${format}`;
      await execFileAsync(ffmpegPath, [
        "-y",
        "-i",
        safeFile(MEDIA_DIR, imageFile),
        "-vf",
        `scale=${width}:-1`,
        path.join(MEDIA_DIR, outFile),
      ]);
      return { content: [{ type: "text", text: urlFor("media", outFile) }] };
    }
  );

  // 13. OpenMontage Plan
  server.registerTool(
    "openmontage_plan",
    {
      description: "Generate an OpenMontage-compatible JSON production plan.",
      inputSchema: {
        topic: z.string().min(1),
        targetLanguage: z.string().optional().default("bn"),
        durationSec: z.number().int().min(10).max(900).optional().default(120),
      },
    },
    async ({ topic, targetLanguage, durationSec }) => {
      const plan = {
        engine: "OpenMontage",
        repo: "https://github.com/OpenMontageInc/OpenMontage",
        pipeline: "multi-speaker-dubbing-and-montage",
        language: targetLanguage,
        durationSec,
        topic,
        speakerMap: DEFAULT_SPEAKER_VOICES,
      };
      return { content: [{ type: "text", text: JSON.stringify(plan, null, 2) }] };
    }
  );

  // 14-16. Voices & Media Management
  server.registerTool("list_voices", { description: "List Gemini TTS voices.", inputSchema: {} }, async () => ({
    content: [{ type: "text", text: VOICES.join(", ") }],
  }));

  server.registerTool("list_media", { description: "List files in /tmp/media.", inputSchema: {} }, async () => {
    const files = fs.readdirSync(MEDIA_DIR);
    return {
      content: [{ type: "text", text: files.length ? files.map((f) => urlFor("media", f)).join("\n") : "Empty" }],
    };
  });

  server.registerTool(
    "delete_media",
    { description: "Delete a file in /tmp/media or 'all'.", inputSchema: { filename: z.string().min(1) } },
    async ({ filename }) => {
      if (filename === "all") {
        for (const f of fs.readdirSync(MEDIA_DIR)) fs.unlinkSync(path.join(MEDIA_DIR, f));
        return { content: [{ type: "text", text: "Cleared" }] };
      }
      fs.unlinkSync(safeFile(MEDIA_DIR, filename));
      return { content: [{ type: "text", text: `Deleted ${filename}` }] };
    }
  );

  return server;
}

app.post("/mcp", async (req, res) => {
  const server = buildServer();
  const transport = new StreamableHTTPServerTransport({ sessionIdGenerator: undefined });
  res.on("close", () => {
    transport.close();
    server.close();
  });
  await server.connect(transport);
  await transport.handleRequest(req, res, req.body);
});

app.listen(PORT, () => console.error(`MCP listening on ${PUBLIC_BASE_URL}/mcp`));
