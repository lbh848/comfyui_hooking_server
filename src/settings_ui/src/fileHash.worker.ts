export type FileHashWorkerRequest = {
  files: File[];
};

export type FileHashWorkerMessage =
  | { type: "progress"; completed: number; total: number }
  | { type: "result"; hashes: string[] }
  | { type: "error"; message: string };

const send = (message: FileHashWorkerMessage) => self.postMessage(message);

async function sha256Hex(file: File): Promise<string> {
  const digest = await crypto.subtle.digest("SHA-256", await file.arrayBuffer());
  const bytes = new Uint8Array(digest);
  let hex = "";
  for (let i = 0; i < bytes.length; i++) {
    hex += bytes[i].toString(16).padStart(2, "0");
  }
  return hex;
}

self.onmessage = async ({ data }: MessageEvent<FileHashWorkerRequest>) => {
  try {
    const files = data.files || [];
    const total = files.length;
    const hashes = new Array<string>(total);
    let next = 0;
    let completed = 0;
    let lastProgress = -Infinity;
    const concurrency = Math.min(total, 8);
    const worker = async () => {
      while (next < total) {
        const index = next++;
        hashes[index] = await sha256Hex(files[index]);
        completed++;
        const now = performance.now();
        if (completed === total || now - lastProgress >= 120) {
          send({ type: "progress", completed, total });
          lastProgress = now;
        }
      }
    };
    await Promise.all(Array.from({ length: concurrency }, worker));
    send({ type: "result", hashes });
  } catch (error) {
    send({ type: "error", message: error instanceof Error ? error.message : String(error) });
  }
};
