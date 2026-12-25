import { defineConfig } from "vite";

// 貼圖放在兩個原型共用的 prototypes/assets，這裡把它當成靜態資料夾
export default defineConfig({
  base: "./",
  publicDir: "../assets",
  build: { target: "es2022", chunkSizeWarningLimit: 1500 },
});
