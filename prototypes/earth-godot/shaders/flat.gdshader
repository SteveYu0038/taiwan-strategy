// 單色發光（城市光點）
shader_type spatial;
render_mode unshaded;

uniform vec3 u_color = vec3(1.0);

void fragment() {
	ALBEDO = u_color;
}
