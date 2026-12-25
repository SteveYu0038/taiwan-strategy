// 著色程式。Godot 版以同樣的算法另寫一份，兩邊的係數保持一致，比較才公平。

export const earthVertex = /* glsl */ `
varying vec2 vUv;
varying vec3 vN;
varying vec3 vW;
void main() {
  vUv = uv;
  vN = normalize(position);
  vec4 w = modelMatrix * vec4(position, 1.0);
  vW = w.xyz;
  gl_Position = projectionMatrix * viewMatrix * w;
}`;

export const earthFragment = /* glsl */ `
uniform sampler2D uDay, uNight, uNormal, uLand, uClouds;
uniform vec3 uSun;
uniform float uTime;
varying vec2 vUv;
varying vec3 vN;
varying vec3 vW;
void main() {
  vec3 N = normalize(vN);
  vec3 V = normalize(cameraPosition - vW);
  vec3 T = normalize(vec3(N.z, 0.0, -N.x)); // 往東
  vec3 B = cross(N, T);                     // 往北
  vec3 nm = texture2D(uNormal, vUv).xyz * 2.0 - 1.0;
  vec3 Np = normalize(T * nm.x + B * nm.y + N * nm.z);
  float land = texture2D(uLand, vUv).r;
  float nl = dot(N, uSun);
  float day = smoothstep(-0.25, 0.45, nl);
  float relief = dot(Np, uSun) - nl;

  // 調色：陸地偏暖，海洋壓暗偏青
  vec3 base = texture2D(uDay, vUv).rgb;
  float lum = dot(base, vec3(0.2126, 0.7152, 0.0722));
  vec3 landCol = mix(vec3(lum), base, 0.7) * vec3(1.22, 1.0, 0.76) * 1.05;
  vec3 seaCol = mix(vec3(0.010, 0.036, 0.058), base * vec3(0.35, 0.75, 0.9), 0.22);
  vec3 albedo = mix(seaCol, landCol, land);

  // 雲的影子：往太陽的方向偏移取樣
  vec2 toSun = vec2(dot(uSun, T), dot(uSun, B)) * 0.004;
  float shadow = 1.0 - 0.4 * smoothstep(0.25, 0.95, texture2D(uClouds, vUv + toSun + vec2(uTime * 0.0006, 0.0)).r);

  float lit = max(clamp(nl * 0.9 + 0.25, 0.0, 1.0) * day + relief * 1.15 * land * day, 0.03 * day);
  vec3 col = albedo * (vec3(0.02, 0.03, 0.05) + vec3(1.0, 0.84, 0.64) * 1.55 * lit * shadow);

  // 海面反光
  vec3 H = normalize(uSun + V);
  col += vec3(1.0, 0.78, 0.5) * pow(max(dot(N, H), 0.0), 260.0) * (1.0 - land) * day * 0.5;

  // 城市燈光：暗面最亮，亮面仍留一些
  float lights = max(texture2D(uNight, vUv).r - 0.08, 0.0) * 1.1;
  col += vec3(1.0, 0.66, 0.30) * pow(lights, 1.3) * land * mix(4.5, 0.5, smoothstep(0.0, 0.6, nl));

  // 大氣邊緣
  float fres = pow(1.0 - max(dot(N, V), 0.0), 3.5);
  col += vec3(0.22, 0.5, 1.0) * fres * (0.15 + 0.9 * day) * 1.2;
  gl_FragColor = vec4(col, 1.0);
}`;

export const cloudFragment = /* glsl */ `
uniform sampler2D uClouds;
uniform vec3 uSun;
uniform float uTime;
varying vec2 vUv;
varying vec3 vN;
void main() {
  float c = texture2D(uClouds, vUv + vec2(uTime * 0.0006, 0.0)).r;
  float day = smoothstep(-0.25, 0.45, dot(normalize(vN), uSun));
  vec3 col = vec3(1.0, 0.94, 0.88) * (0.03 + 1.25 * day);
  gl_FragColor = vec4(col, smoothstep(0.3, 0.95, c) * 0.42);
}`;

export const haloFragment = /* glsl */ `
uniform vec3 uSun;
uniform float uRadius;
varying vec3 vW;
void main() {
  // 視線離地心最近的距離，決定光暈的強弱
  vec3 dir = normalize(vW - cameraPosition);
  float closest = length(cross(cameraPosition, dir));
  float a = clamp((closest - 1.0) / (uRadius - 1.0), 0.0, 1.0);
  vec3 p = cameraPosition - dir * dot(cameraPosition, dir);
  float sunSide = smoothstep(-0.5, 0.5, dot(normalize(p), uSun));
  gl_FragColor = vec4(vec3(0.25, 0.52, 1.0) * pow(1.0 - a, 4.0) * (0.12 + 1.1 * sunSide), 1.0);
}`;

export const routeFragment = /* glsl */ `
uniform vec3 uColor;
uniform float uTime, uRepeat, uPhase;
varying vec2 vUv;
void main() {
  float f = fract(vUv.x * uRepeat - uTime * 0.25 + uPhase);
  float pulse = smoothstep(0.0, 0.1, f) * smoothstep(0.55, 0.1, f);
  float ends = smoothstep(0.0, 0.03, vUv.x) * smoothstep(1.0, 0.97, vUv.x);
  gl_FragColor = vec4(uColor * (0.3 + 1.5 * pulse) * ends, 1.0);
}`;

export const veilFragment = /* glsl */ `
uniform sampler2D uClouds;
uniform float uFade, uTime;
varying vec2 vUv;
void main() {
  float c = texture2D(uClouds, vUv * vec2(0.25, 0.5) + vec2(uTime * 0.02, 0.3)).r;
  float d = texture2D(uClouds, vUv * vec2(0.12, 0.24) - vec2(uTime * 0.013, 0.1)).r;
  float a = uFade * clamp(0.55 + 0.9 * (c * 0.6 + d * 0.4), 0.0, 1.0);
  gl_FragColor = vec4(vec3(0.9, 0.92, 0.96) * 1.1, a * smoothstep(0.0, 0.35, uFade + c * 0.3));
}`;
