// 網頁版原型的自動截圖。需要另外安裝 playwright；先在 earth-web 執行 npm run build 與 npm run preview。
// 用法：node shot_web.cjs <畫質 low|mid|high> '<JSON：[[時間, 經度, 緯度, 距離, 俯衝 0 到 1], ...]>' <輸出資料夾>
// 沒有顯示卡的機器會用軟體繪圖，畫面正確但很慢，量到的格率沒有意義。
const { chromium } = require('playwright');
(async () => {
  const [quality = 'mid', shots = '[[2,104,22,3.3,0]]', out = '.'] = process.argv.slice(2);
  const browser = await chromium.launch({ args: ['--use-angle=swiftshader', '--enable-unsafe-swiftshader', '--ignore-gpu-blocklist'] });
  const page = await browser.newPage({ viewport: { width: 1600, height: 900 }, deviceScaleFactor: 1 });
  page.on('pageerror', (e) => console.log('頁面錯誤：' + e.message));
  await page.goto(`http://localhost:4173/?manual=1&quality=${quality}`, { waitUntil: 'load' });
  await page.waitForFunction('window.__ready === true', null, { timeout: 120000 });
  let i = 0;
  for (const s of JSON.parse(shots)) {
    await page.evaluate(([t, lon, lat, d, dive]) => window.__renderOnce(t, lon, lat, d, dive), s);
    await page.screenshot({ path: `${out}/web_${i++}.png` });
  }
  await browser.close();
})();
