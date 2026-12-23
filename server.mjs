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
const AUDIO_DIR = path.resolve("/tmp/audio");
fs.mkdirSync(AUDIO_DIR, { recursive: true });

const ai = new GoogleGenAI({ apiKey: process.env.GEMINI_API_KEY });

const app = express();
app.use(express.json());
app.use("/audio", express.static(AUDIO_DIR));

app.use("/mcp", (req, res, next) => {
  if (!MCP_BEARER_TOKEN) return next();
  const auth = req.headers.authorization || "";
  if (auth !== `Bearer ${MCP_BEARER_TOKEN}`) {
    return res.status(401).json({ error: "Unauthorized" });
  }
  next();
});

function buildServer() {
  const server = new McpServer({ name: "ai-studio-tts-mcp", version: "1.0.0" });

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
      fs.writeFileSync(path.join(AUDIO_DIR, file), Buffer.from(audioPart.inlineData.data, "base64"));

      return {
        content: [{ type: "text", text: `${PUBLIC_BASE_URL}/audio/${file}` }],
      };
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
