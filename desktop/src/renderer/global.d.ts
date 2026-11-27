import type { GeneLensApi } from "../shared/ipc";

declare global {
  interface Window {
    genelens: GeneLensApi;
  }
}
export {};
