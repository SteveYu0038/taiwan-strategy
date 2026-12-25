// 地球表面。算法與係數和網頁版 earth-web/src/shaders.js 保持一致，比較才公平。
shader_type spatial;
render_mode unshaded, cull_back;

uniform sampler2D u_day : source_color, filter_linear_mipmap_anisotropic, repeat_enable;
uniform sampler2D u_night : filter_linear_mipmap_anisotropic, repeat_enable;
uniform sampler2D u_normal : filter_linear_mipmap_anisotropic, repeat_enable;
uniform sampler2D u_land : filter_linear_mipmap_anisotropic, repeat_enable;
uniform sampler2D u_clouds : filter_linear_mipmap_anisotropic, repeat_enable;
uniform vec3 u_sun;
uniform float u_time;
varying vec3 v_n;
varying vec3 v_w;

void vertex() {
	v_n = normalize(VERTEX);
	v_w = (MODEL_MATRIX * vec4(VERTEX, 1.0)).xyz;
}

void fragment() {
	vec3 N = normalize(v_n);
	vec3 V = normalize(CAMERA_POSITION_WORLD - v_w);
	vec3 T = normalize(vec3(N.z, 0.0, -N.x)); // 往東
	vec3 B = cross(N, T);                     // 往北
	vec3 nm = texture(u_normal, UV).xyz * 2.0 - 1.0;
	vec3 Np = normalize(T * nm.x + B * nm.y + N * nm.z);
	float land = texture(u_land, UV).r;
	float nl = dot(N, u_sun);
	float day = smoothstep(-0.25, 0.45, nl);
	float relief = dot(Np, u_sun) - nl;

	// 調色：陸地偏暖，海洋壓暗偏青
	vec3 base = texture(u_day, UV).rgb;
	float lum = dot(base, vec3(0.2126, 0.7152, 0.0722));
	vec3 land_col = mix(vec3(lum), base, 0.7) * vec3(1.22, 1.0, 0.76) * 1.05;
	vec3 sea_col = mix(vec3(0.010, 0.036, 0.058), base * vec3(0.35, 0.75, 0.9), 0.22);
	vec3 albedo = mix(sea_col, land_col, land);

	// 雲的影子：往太陽的方向偏移取樣。這裡的貼圖 v 軸朝南，所以北向分量取負
	vec2 to_sun = vec2(dot(u_sun, T), -dot(u_sun, B)) * 0.004;
	float shadow = 1.0 - 0.4 * smoothstep(0.25, 0.95, texture(u_clouds, UV + to_sun + vec2(u_time * 0.0006, 0.0)).r);

	float lit = max(clamp(nl * 0.9 + 0.25, 0.0, 1.0) * day + relief * 1.15 * land * day, 0.03 * day);
	vec3 col = albedo * (vec3(0.02, 0.03, 0.05) + vec3(1.0, 0.84, 0.64) * 1.55 * lit * shadow);

	// 海面反光
	vec3 H = normalize(u_sun + V);
	col += vec3(1.0, 0.78, 0.5) * pow(max(dot(N, H), 0.0), 260.0) * (1.0 - land) * day * 0.5;

	// 城市燈光：暗面最亮，亮面仍留一些
	float lights = max(texture(u_night, UV).r - 0.08, 0.0) * 1.1;
	col += vec3(1.0, 0.66, 0.30) * pow(lights, 1.3) * land * mix(4.5, 0.5, smoothstep(0.0, 0.6, nl));

	// 大氣邊緣
	float fres = pow(1.0 - max(dot(N, V), 0.0), 3.5);
	col += vec3(0.22, 0.5, 1.0) * fres * (0.15 + 0.9 * day) * 1.2;
	ALBEDO = col;
}
