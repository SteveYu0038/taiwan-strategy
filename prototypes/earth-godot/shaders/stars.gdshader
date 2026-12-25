// 星點：用頂點顏色。注意：著色程式只要寫了 POINT_SIZE，Godot 就會把整個網格當成點來畫，所以和光點分開
shader_type spatial;
render_mode unshaded;

void vertex() {
	POINT_SIZE = 1.6;
}

void fragment() {
	ALBEDO = COLOR.rgb;
}
