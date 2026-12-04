import type { FileHashWorkerMessage } from "./fileHash.worker";

export function hashFilesInWorker(
  files: readonly File[],
  cache: WeakMap<File, string>,
  signal: AbortSignal,
  onProgress?: (completed: number, total: number) => void,
): Promise<string[]> {
  signal.throwIfAborted();
  const total = files.length;
  const result = new Array<string>(total);
  const missingFiles: File[] = [];
  const missingIndexes: number[] = [];
  let cachedCount = 0;
  for (let index = 0; index < total; index++) {
    const existing = cache.get(files[index]);
    if (existing) {
      result[index] = existing;
      cachedCount++;
    } else {
      missingIndexes.push(index);
      missingFiles.push(files[index]);
    }
  }
  if (!missingFiles.length) {
    onProgress?.(total, total);
    return Promise.resolve(result);
  }
  onProgress?.(cachedCount, total);
  return new Promise((resolve, reject) => {
    const worker = new Worker(new URL("./fileHash.worker.ts", import.meta.url), { type: "module" });
    const cleanup = () => {
      worker.terminate();
      signal.removeEventListener("abort", abort);
    };
    const abort = () => {
      cleanup();
      reject(signal.reason);
    };
    signal.addEventListener("abort", abort, { once: true });
    worker.onmessage = ({ data }: MessageEvent<FileHashWorkerMessage>) => {
      if (data.type === "progress") {
        onProgress?.(cachedCount + data.completed, total);
      } else if (data.type === "result") {
        cleanup();
        for (let i = 0; i < missingIndexes.length; i++) {
          const hash = data.hashes[i];
          const targetIndex = missingIndexes[i];
          cache.set(files[targetIndex], hash);
          result[targetIndex] = hash;
        }
        resolve(result);
      } else {
        cleanup();
        reject(new Error(data.message));
      }
    };
    worker.onerror = event => {
      event.preventDefault();
      cleanup();
      reject(new Error(event.message || "이미지 해시 계산에 실패했습니다."));
    };
    worker.onmessageerror = () => {
      cleanup();
      reject(new Error("이미지 해시 결과를 읽지 못했습니다."));
    };
    try {
      worker.postMessage({ files: missingFiles });
    } catch (error) {
      cleanup();
      reject(error);
    }
  });
}
