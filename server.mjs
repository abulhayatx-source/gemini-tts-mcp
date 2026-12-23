import crypto from "node:crypto";
import fs from "node:fs";
import path from "node:path";
import express from "express";
import { z } from "zod";
import { GoogleGenAI } from "@google/genai";
import { McpServer } from "@modelcontextprotocol/sdk/server/mcp.js";
import { StreamableHTTPServerTransport } from "@modelcontextprotocol/sdk/server/streamableHttp.js";

const PORT = Number(process.env.PORT || 8080);
const MCP_BEARER_TOKEN = process.env.MCP_BEARER_TOKEN;
const PUBLIC_BASE_URL = (process.env.PUBLIC_BASE_URL || `http://localhost:${PORT}`).replace(/\/$/, "");

const MEDIA_DIR = path.resolve("/tmp/media");
fs.mkdirSync(MEDIA_DIR, { recursive: true });

const ai = new GoogleGenAI({ apiKey: process.env.GEMINI_API_KEY });
const VOICES = ["Puck", "Charon", "Kore", "Fenrir", "Aoede", "Leda", "Orus", "Zephyr"];

const app = express();
app.use(express.json({ limit: "10mb" }));
app.use("/media", express.static(MEDIA_DIR));
// পুরোনো /audio লিংক সাপোর্টের জন্য একই ফোল্ডার সার্ভ করা হলো
app.use("/audio", express.static(MEDIA_DIR));

app.use("/mcp", (req, res, next) => {
  if (!MCP_BEARER_TOKEN) return next();
  const auth = req.headers.authorization || "";
  if (auth !== `Bearer ${MCP_BEARER_TOKEN}`) {
    return res.status(401).json({ error: "Unauthorized" });
  }
  next();
});

function buildServer() {
  const server = new McpServer({ name: "ai-studio-mcp-suite", version: "2.0.0" });

  // 1) TTS জেনারেশন
  server.registerTool(
    "generate_tts",
    {
      description: "Generate speech audio from text using Google AI Studio Gemini API.",
      inputSchema: {
        text: z.string().min(1).max(2000),
        voiceName: z.string().optional().default("Puck"),
        model: z.string().optional().default("gemini-2.5-flash-preview-tts"),
      },
    },
    async ({ text, voiceName, model }) => {
      const res = await ai.models.generateContent({
        model,
        contents: text,
        config: {
          responseModalities: ["AUDIO"],
          speechConfig: { voiceConfig: { prebuiltVoiceConfig: { voiceName } } },
        },
      });

      const audioPart = res.candidates?.[0]?.content?.parts?.find((p) => p.inlineData?.data);
      if (!audioPart?.inlineData?.data) {
        return { content: [{ type: "text", text: "অডিও তৈরি করা যায়নি।" }], isError: true };
      }

      const ext = (audioPart.inlineData.mimeType || "").includes("mp3") ? "mp3" : "wav";
      const file = `${crypto.randomUUID()}.${ext}`;
      fs.writeFileSync(path.join(MEDIA_DIR, file), Buffer.from(audioPart.inlineData.data, "base64"));

      return { content: [{ type: "text", text: `${PUBLIC_BASE_URL}/media/${file}` }] };
    }
  );

  // 2) ভয়েস লিস্ট
  server.registerTool(
    "list_voices",
    {
      description: "List available prebuilt voice names for generate_tts.",
      inputSchema: {},
    },
    async () => ({
      content: [{ type: "text", text: VOICES.join(", ") }],
    })
  );

  // 3) অস্থায়ী ফাইল লিস্ট
  server.registerTool(
    "list_audio",
    {
      description: "List temporary audio/media files currently stored on the server.",
      inputSchema: {},
    },
    async () => {
      const files = fs.readdirSync(MEDIA_DIR);
      const text = files.length
        ? files.map((f) => `${PUBLIC_BASE_URL}/media/${f}`).join("\n")
        : "কোনো ফাইল নেই।";
      return { content: [{ type: "text", text }] };
    }
  );

  // 4) অস্থায়ী ফাইল ডিলিট
  server.registerTool(
    "delete_audio",
    {
      description: "Delete a specific temporary file by filename or 'all'.",
      inputSchema: {
        filename: z.string().min(1),
      },
    },
    async ({ filename }) => {
      if (filename === "all") {
        for (const f of fs.readdirSync(MEDIA_DIR)) {
          fs.unlinkSync(path.join(MEDIA_DIR, f));
        }
        return { content: [{ type: "text", text: "সব ফাইল মুছে ফেলা হয়েছে।" }] };
      }
      const safeName = path.basename(filename);
      const target = path.join(MEDIA_DIR, safeName);
      if (!fs.existsSync(target)) {
        return { content: [{ type: "text", text: "ফাইলটি পাওয়া যায়নি।" }], isError: true };
      }
      fs.unlinkSync(target);
      return { content: [{ type: "text", text: `${safeName} মুছে ফেলা হয়েছে।` }] };
    }
  );

  // 5) টেক্সট ও রিজনিং
  server.registerTool(
    "gemini_generate",
    {
      description: "Generate text, code, or analysis using Gemini.",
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

      return { content: [{ type: "text", text: res.text || "কোনো উত্তর পাওয়া যায়নি।" }] };
    }
  );

  // 6) Google Search Grounding (ওয়েব সার্চ)
  server.registerTool(
    "gemini_web_search",
    {
      description: "Search the web using Gemini with Google Search grounding.",
      inputSchema: {
        query: z.string().min(1).max(1000),
        model: z.string().optional().default("gemini-2.5-flash"),
      },
    },
    async ({ query, model }) => {
      const res = await ai.models.generateContent({
        model,
        contents: query,
        config: {
          tools: [{ googleSearch: {} }],
        },
      });

      const chunks = res.candidates?.[0]?.groundingMetadata?.groundingChunks || [];
      const sources = chunks
        .map((c) => c.web?.uri)
        .filter(Boolean)
        .slice(0, 5);

      const output = [res.text || "", sources.length ? `\nSources:\n${sources.join("\n")}` : ""]
        .filter(Boolean)
        .join("\n");

      return { content: [{ type: "text", text: output || "কোনো ফলাফল পাওয়া যায়নি।" }] };
    }
  );

  // 7) ইমেজ জেনারেশন (Imagen)
  server.registerTool(
    "generate_image",
    {
      description: "Generate an image from a prompt using Imagen and return a public URL.",
      inputSchema: {
        prompt: z.string().min(1).max(2000),
        model: z.string().optional().default("imagen-3.0-generate-002"),
        aspectRatio: z.enum(["1:1", "3:4", "4:3", "9:16", "16:9"]).optional().default("1:1"),
      },
    },
    async ({ prompt, model, aspectRatio }) => {
      const res = await ai.models.generateImages({
        model,
        prompt,
        config: {
          numberOfImages: 1,
          outputMimeType: "image/png",
          aspectRatio,
        },
      });

      const base64 = res.generatedImages?.[0]?.image?.imageBytes;
      if (!base64) {
        return { content: [{ type: "text", text: "ছবি তৈরি করা যায়নি।" }], isError: true };
      }

      const file = `${crypto.randomUUID()}.png`;
      fs.writeFileSync(path.join(MEDIA_DIR, file), Buffer.from(base64, "base64"));

      return { content: [{ type: "text", text: `${PUBLIC_BASE_URL}/media/${file}` }] };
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
