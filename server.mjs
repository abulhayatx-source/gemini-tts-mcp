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

const safeFile = (dir, name) => path.join(dir, path.basename(name));
const urlFor = (route, file) => `${PUBLIC_BASE_URL}/${route}/${file}`;

async function downloadToFile(url, destPath) {
  const res = await fetch(url);
  if (!res.ok) throw new Error(`Download failed: ${res.status}`);
  const buf = Buffer.from(await res.arrayBuffer());
  fs.writeFileSync(destPath, buf);
}

const app = express();
app.use(express.json({ limit: "15mb" }));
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
  const server = new McpServer({ name: "ai-studio-media-mcp", version: "3.0.0" });

  // 1. Text / Code Generation
  server.registerTool(
    "gemini_generate",
    {
      description: "Generate text, scripts, or code with Gemini.",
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

  // 2. Web Search Grounding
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

  // 4. TTS
  server.registerTool(
    "generate_tts",
    {
      description: "Generate speech audio from text using Gemini TTS.",
      inputSchema: {
        text: z.string().min(1).max(3000),
        voiceName: z.string().optional().default("Puck"),
      },
    },
    async ({ text, voiceName }) => {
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
      const ext = (part.inlineData.mimeType || "").includes("mp3") ? "mp3" : "wav";
      const file = `${crypto.randomUUID()}.${ext}`;
      fs.writeFileSync(path.join(MEDIA_DIR, file), Buffer.from(part.inlineData.data, "base64"));
      return { content: [{ type: "text", text: urlFor("media", file) }] };
    }
  );

  // 5. Voice Profile Saver
  server.registerTool(
    "save_voice_profile",
    {
      description: "Save a reference audio URL/file as a named voice profile for dubbing workflows.",
      inputSchema: {
        profileName: z.string().min(1).max(60),
        sourceUrlOrFile: z.string().min(1),
        baseVoice: z.string().optional().default("Kore"),
      },
    },
    async ({ profileName, sourceUrlOrFile, baseVoice }) => {
      const slug = profileName.replace(/[^a-zA-Z0-9_-]/g, "_");
      const outAudio = path.join(VOICE_DIR, `${slug}.wav`);
      if (/^https?:\/\//i.test(sourceUrlOrFile)) {
        const tmp = path.join(VOICE_DIR, `${slug}_raw`);
        await downloadToFile(sourceUrlOrFile, tmp);
        await execFileAsync(ffmpegPath, ["-y", "-i", tmp, "-ar", "24000", "-ac", "1", outAudio]);
        fs.unlinkSync(tmp);
      } else {
        await execFileAsync(ffmpegPath, ["-y", "-i", safeFile(MEDIA_DIR, sourceUrlOrFile), "-ar", "24000", "-ac", "1", outAudio]);
      }
      fs.writeFileSync(path.join(VOICE_DIR, `${slug}.json`), JSON.stringify({ profileName, baseVoice }));
      return { content: [{ type: "text", text: `Saved profile: ${slug} (${urlFor("voices", `${slug}.wav`)})` }] };
    }
  );

  // 6. Voice-Profile Bangla Dubbing
  server.registerTool(
    "clone_dub_video",
    {
      description: "Dub a video into Bangla using a saved voice profile (or base voice) and FFmpeg mix.",
      inputSchema: {
        videoUrlOrFile: z.string().min(1),
        scriptBangla: z.string().min(1).max(4000),
        profileName: z.string().optional(),
        baseVoice: z.string().optional().default("Kore"),
        keepBgVolume: z.number().min(0).max(1).optional().default(0.15),
      },
    },
    async ({ videoUrlOrFile, scriptBangla, profileName, baseVoice, keepBgVolume }) => {
      const id = crypto.randomUUID();
      const videoPath = path.join(MEDIA_DIR, `${id}_in.mp4`);
      if (/^https?:\/\//i.test(videoUrlOrFile)) {
        await downloadToFile(videoUrlOrFile, videoPath);
      } else {
        fs.copyFileSync(safeFile(MEDIA_DIR, videoUrlOrFile), videoPath);
      }

      let chosenVoice = baseVoice;
      let refWav = null;
      if (profileName) {
        const slug = profileName.replace(/[^a-zA-Z0-9_-]/g, "_");
        const metaPath = path.join(VOICE_DIR, `${slug}.json`);
        if (fs.existsSync(metaPath)) {
          chosenVoice = JSON.parse(fs.readFileSync(metaPath, "utf8")).baseVoice || baseVoice;
        }
        const candidate = path.join(VOICE_DIR, `${slug}.wav`);
        if (fs.existsSync(candidate)) refWav = candidate;
      }

      const ttsRes = await ai.models.generateContent({
        model: "gemini-2.5-flash-preview-tts",
        contents: scriptBangla,
        config: {
          responseModalities: ["AUDIO"],
          speechConfig: { voiceConfig: { prebuiltVoiceConfig: { voiceName: chosenVoice } } },
        },
      });
      const part = ttsRes.candidates?.[0]?.content?.parts?.find((p) => p.inlineData?.data);
      if (!part?.inlineData?.data) return { content: [{ type: "text", text: "ডাবিং অডিও হয়নি।" }], isError: true };

      const rawDub = path.join(MEDIA_DIR, `${id}_dub_raw.wav`);
      const finalDub = path.join(MEDIA_DIR, `${id}_dub.wav`);
      fs.writeFileSync(rawDub, Buffer.from(part.inlineData.data, "base64"));

      if (refWav) {
        await execFileAsync(ffmpegPath, [
          "-y", "-i", rawDub, "-i", refWav,
          "-filter_complex", "[0:a][1:a]loudnorm=I=-16:TP=-1.5:LRA=11[a]",
          "-map", "[a]", finalDub,
        ]);
      } else {
        fs.copyFileSync(rawDub, finalDub);
      }

      const outFile = `${id}_bangla_dub.mp4`;
      const outPath = path.join(MEDIA_DIR, outFile);
      await execFileAsync(ffmpegPath, [
        "-y", "-i", videoPath, "-i", finalDub,
        "-filter_complex", `[0:a]volume=${keepBgVolume}[bg];[1:a]volume=1.35[dub];[bg][dub]amix=inputs=2:duration=first[aout]`,
        "-map", "0:v:0", "-map", "[aout]", "-c:v", "copy", "-c:a", "aac", "-shortest", outPath,
      ]);

      return { content: [{ type: "text", text: urlFor("media", outFile) }] };
    }
  );

  // 7. Audio Mix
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
        "-i", safeFile(MEDIA_DIR, primaryFile),
        "-i", safeFile(MEDIA_DIR, bgmFile),
        "-filter_complex", `[1:a]volume=${bgmVolume}[bgm];[0:a][bgm]amix=inputs=2:duration=first[aout]`,
        "-map", "[aout]", "-c:a", "libmp3lame", path.join(MEDIA_DIR, outFile),
      ]);
      return { content: [{ type: "text", text: urlFor("media", outFile) }] };
    }
  );

  // 8. Video Trim & Resize
  server.registerTool(
    "video_edit",
    {
      description: "Trim and resize a video file in /tmp/media.",
      inputSchema: {
        videoFile: z.string().min(1),
        startSec: z.number().min(0).optional().default(0),
        durationSec: z.number().min(1).max(60).optional().default(15),
        width: z.number().int().optional().default(1080),
        height: z.number().int().optional().default(1920),
      },
    },
    async ({ videoFile, startSec, durationSec, width, height }) => {
      const outFile = `${crypto.randomUUID()}_cut.mp4`;
      await execFileAsync(ffmpegPath, [
        "-y", "-ss", String(startSec), "-t", String(durationSec),
        "-i", safeFile(MEDIA_DIR, videoFile),
        "-vf", `scale=${width}:${height}:force_original_aspect_ratio=decrease,pad=${width}:${height}:(ow-iw)/2:(oh-ih)/2`,
        "-c:v", "libx264", "-preset", "ultrafast", "-c:a", "aac",
        path.join(MEDIA_DIR, outFile),
      ]);
      return { content: [{ type: "text", text: urlFor("media", outFile) }] };
    }
  );

  // 9. Video Concat
  server.registerTool(
    "video_concat",
    {
      description: "Concatenate multiple video filenames in /tmp/media.",
      inputSchema: { files: z.array(z.string().min(1)).min(2).max(10) },
    },
    async ({ files }) => {
      const id = crypto.randomUUID();
      const listPath = path.join(MEDIA_DIR, `${id}.txt`);
      fs.writeFileSync(listPath, files.map((f) => `file '${safeFile(MEDIA_DIR, f)}'`).join("\n"));
      const outFile = `${id}_merged.mp4`;
      await execFileAsync(ffmpegPath, ["-y", "-f", "concat", "-safe", "0", "-i", listPath, "-c", "copy", path.join(MEDIA_DIR, outFile)]);
      return { content: [{ type: "text", text: urlFor("media", outFile) }] };
    }
  );

  // 10. Burn SRT Subtitles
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
        "-y", "-i", safeFile(MEDIA_DIR, videoFile),
        "-vf", `subtitles='${srtEscaped}'`,
        "-c:v", "libx264", "-preset", "ultrafast", "-c:a", "aac",
        path.join(MEDIA_DIR, outFile),
      ]);
      return { content: [{ type: "text", text: urlFor("media", outFile) }] };
    }
  );

  // 11. Image Resize / Convert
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
      await execFileAsync(ffmpegPath, ["-y", "-i", safeFile(MEDIA_DIR, imageFile), "-vf", `scale=${width}:-1`, path.join(MEDIA_DIR, outFile)]);
      return { content: [{ type: "text", text: urlFor("media", outFile) }] };
    }
  );

  // 12. OpenMontage Production Plan
  server.registerTool(
    "openmontage_plan",
    {
      description: "Generate an OpenMontage-compatible JSON production plan for local/Colab execution.",
      inputSchema: {
        topic: z.string().min(1),
        targetLanguage: z.string().optional().default("bn"),
        durationSec: z.number().int().min(10).max(300).optional().default(60),
      },
    },
    async ({ topic, targetLanguage, durationSec }) => {
      const plan = {
        engine: "OpenMontage",
        repo: "https://github.com/OpenMontageInc/OpenMontage",
        pipeline: "dubbing-and-montage",
        language: targetLanguage,
        durationSec,
        topic,
        localRun: ["git clone https://github.com/OpenMontageInc/OpenMontage.git", "ffmpeg + python pipeline"],
      };
      return { content: [{ type: "text", text: JSON.stringify(plan, null, 2) }] };
    }
  );

  // 13-15. Voices & Media Management
  server.registerTool("list_voices", { description: "List Gemini TTS voices.", inputSchema: {} }, async () => ({
    content: [{ type: "text", text: VOICES.join(", ") }],
  }));

  server.registerTool("list_media", { description: "List files in /tmp/media.", inputSchema: {} }, async () => {
    const files = fs.readdirSync(MEDIA_DIR);
    return { content: [{ type: "text", text: files.length ? files.map((f) => urlFor("media", f)).join("\n") : "Empty" }] };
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
