extends Node3D
# 蕃薯的博弈｜畫面技術驗證原型（Godot 版）
# 目的只有一個：量測「夜航地球」這個場景在這種技術下的畫質與效能。用完可丟棄，不是遊戲本體。
# 場景、貼圖、鏡頭路徑和著色算法都與網頁版 earth-web 相同。
#
# 啟動參數（寫在 -- 之後）：
#   --quality=low|mid|high   畫質
#   --bench                  執行量測，結果印在終端機並寫成 JSON
#   --uncapped               量測時關掉垂直同步，看沒有上限時的格率
#   --out=路徑               量測結果的檔名（預設 user://bench.json）
#   --quit                   量測完自動結束
#   --shot=路徑 --time= --lon= --lat= --dist= --dive=   畫指定的一格存成圖片後結束

const QUALITY := {
	"low": {"label": "低", "height": 1080, "segments": 128, "night": "4k", "glow": false, "msaa": Viewport.MSAA_DISABLED},
	"mid": {"label": "中", "height": 1440, "segments": 192, "night": "4k", "glow": true, "msaa": Viewport.MSAA_4X},
	"high": {"label": "高", "height": 2160, "segments": 256, "night": "8k", "glow": true, "msaa": Viewport.MSAA_4X},
}
const HALO_RADIUS := 1.16

var args := {}
var assets := ""
var data := {}
var quality := ""
var sun := Vector3.ZERO
var view := {"lon": 0.0, "lat": 0.0, "dist": 3.3}
var spin := true
var dive := 0.0
var dive_target := 0.0
var time := 0.0
var dragging := false

var camera: Camera3D
var env: Environment
var earth: MeshInstance3D
var earth_mat: ShaderMaterial
var veil_mat: ShaderMaterial
var timed_mats: Array[ShaderMaterial] = []
var night_tex := {}
var labels: Array = []
var hud: Label
var result_box: Label
var quality_buttons := {}
var dive_button: Button
var frames: PackedFloat64Array = []
var last_usec := 0
var hud_at := 0
var bench := {}
var tiering := {"night8kLoadMs": null, "night8kFirstFrameMs": null}
var tiering_pending := false


func _ready() -> void:
	for a in OS.get_cmdline_user_args():
		var kv := a.trim_prefix("--").split("=", true, 1)
		args[kv[0]] = kv[1] if kv.size() > 1 else "1"
	assets = _find_assets()
	data = JSON.parse_string(FileAccess.get_file_as_string(assets.path_join("scene.json")))
	sun = lon_lat(data.sun.lon, data.sun.lat)
	view = {"lon": float(data.camera.lon), "lat": float(data.camera.lat), "dist": float(data.camera.distance)}

	_build_world()
	_build_routes_and_cities()
	_build_ui()
	set_quality(args.get("quality", "mid") if QUALITY.has(args.get("quality", "mid")) else "mid")
	get_viewport().size_changed.connect(_apply_resolution)
	last_usec = Time.get_ticks_usec()
	if args.has("shot"):
		_shot()
	elif args.has("bench"):
		start_bench()


# 貼圖和場景資料與網頁版共用，放在專案外的 prototypes/assets；匯出後則放在執行檔旁邊
func _find_assets() -> String:
	var beside := OS.get_executable_path().get_base_dir().path_join("assets")
	if FileAccess.file_exists(beside.path_join("scene.json")):
		return beside
	return ProjectSettings.globalize_path("res://").path_join("../assets").simplify_path()


# 經緯度轉成單位球上的點。貼圖的經度 0 在 +x，往東是 -z
func lon_lat(lon: float, lat: float, r: float = 1.0) -> Vector3:
	var a := deg_to_rad(lon)
	var b := deg_to_rad(lat)
	return Vector3(cos(b) * cos(a), sin(b), -cos(b) * sin(a)) * r


func load_texture(file: String) -> ImageTexture:
	var t0 := Time.get_ticks_msec()
	var img := Image.load_from_file(assets.path_join("earth").path_join(file))
	img.generate_mipmaps()
	var tex := ImageTexture.create_from_image(img)
	tex.set_meta("load_ms", Time.get_ticks_msec() - t0)
	return tex


func make_sphere(radius: float, segs: int, rings: int) -> ArrayMesh:
	var verts := PackedVector3Array()
	var uvs := PackedVector2Array()
	var idx := PackedInt32Array()
	for iy in rings + 1:
		var v := float(iy) / rings
		for ix in segs + 1:
			var u := float(ix) / segs
			verts.append(lon_lat((u - 0.5) * 360.0, 90.0 - 180.0 * v, radius))
			uvs.append(Vector2(u, v))
	for iy in rings:
		for ix in segs:
			var a := iy * (segs + 1) + ix
			var b := a + segs + 1
			idx.append_array([a, a + 1, b, a + 1, b + 1, b])
	return _mesh(Mesh.PRIMITIVE_TRIANGLES, verts, uvs, idx)


func _mesh(primitive: int, verts: PackedVector3Array, uvs = null, idx = null, colors = null) -> ArrayMesh:
	var arrays := []
	arrays.resize(Mesh.ARRAY_MAX)
	arrays[Mesh.ARRAY_VERTEX] = verts
	if uvs != null:
		arrays[Mesh.ARRAY_TEX_UV] = uvs
	if idx != null:
		arrays[Mesh.ARRAY_INDEX] = idx
	if colors != null:
		arrays[Mesh.ARRAY_COLOR] = colors
	var mesh := ArrayMesh.new()
	mesh.add_surface_from_arrays(primitive, arrays)
	return mesh


func _material(shader: String, params: Dictionary, priority: int = 0) -> ShaderMaterial:
	var mat := ShaderMaterial.new()
	mat.shader = load("res://shaders/%s.gdshader" % shader)
	mat.render_priority = priority
	for k in params:
		mat.set_shader_parameter(k, params[k])
	return mat


func _add(mesh: Mesh, mat: Material, parent: Node = self) -> MeshInstance3D:
	var mi := MeshInstance3D.new()
	mi.mesh = mesh
	mi.material_override = mat
	mi.cast_shadow = GeometryInstance3D.SHADOW_CASTING_SETTING_OFF
	parent.add_child(mi)
	return mi


func _build_world() -> void:
	env = Environment.new()
	env.background_mode = Environment.BG_COLOR
	env.background_color = Color.BLACK
	env.ambient_light_source = Environment.AMBIENT_SOURCE_DISABLED
	env.tonemap_mode = Environment.TONE_MAPPER_ACES
	env.tonemap_exposure = 0.9
	env.tonemap_white = 6.0
	env.glow_intensity = 2.5
	env.glow_strength = 1.0
	env.glow_bloom = 0.0
	env.glow_hdr_threshold = 1.0
	env.glow_hdr_scale = 2.0
	for level in 7:
		env.set_glow_level(level, 1.0 if level >= 2 else 0.0)
	env.glow_blend_mode = Environment.GLOW_BLEND_MODE_ADDITIVE
	var we := WorldEnvironment.new()
	we.environment = env
	add_child(we)

	camera = Camera3D.new()
	camera.fov = data.camera.fov
	camera.near = 0.05
	camera.far = 200.0
	add_child(camera)

	var clouds_tex := load_texture("earth_clouds_2k.jpg")
	night_tex["4k"] = load_texture("earth_night_4k.jpg")
	earth_mat = _material("earth", {
		"u_day": load_texture("earth_day_4k.jpg"), "u_night": night_tex["4k"],
		"u_normal": load_texture("earth_normal_4k.jpg"), "u_land": load_texture("earth_land_2k.jpg"),
		"u_clouds": clouds_tex, "u_sun": sun,
	})
	earth = _add(make_sphere(1.0, 256, 128), earth_mat)
	var cloud_mat := _material("clouds", {"u_clouds": clouds_tex, "u_sun": sun}, 1)
	_add(make_sphere(1.006, 128, 64), cloud_mat)
	_add(make_sphere(HALO_RADIUS, 96, 48), _material("halo", {"u_sun": sun, "u_radius": HALO_RADIUS}, 2))
	timed_mats.append(earth_mat)
	timed_mats.append(cloud_mat)

	# 星空：與網頁版用同一個亂數序列
	var pos := PackedVector3Array()
	var col := PackedColorArray()
	var s := [12345]
	var rnd := func() -> float:
		s[0] = (s[0] * 1664525 + 1013904223) & 0xFFFFFFFF
		return s[0] / 4294967296.0
	for i in 3500:
		var z: float = rnd.call() * 2.0 - 1.0
		var a: float = rnd.call() * TAU
		var r := sqrt(1.0 - z * z)
		pos.append(Vector3(r * cos(a), z, r * sin(a)) * 80.0)
		var b: float = 0.25 + pow(rnd.call(), 4.0) * 1.1
		col.append(Color(b, b * (0.9 + rnd.call() * 0.1), b * (0.85 + rnd.call() * 0.3)))
	_add(_mesh(Mesh.PRIMITIVE_POINTS, pos, null, null, col), _material("stars", {}))

	# 穿雲轉場用的雲幕，畫在所有東西之上
	veil_mat = _material("veil", {"u_clouds": clouds_tex, "u_fade": 0.0}, 10)
	var quad := QuadMesh.new()
	quad.size = Vector2(2, 2)
	var veil := _add(quad, veil_mat, camera)
	veil.extra_cull_margin = 16384.0
	timed_mats.append(veil_mat)


func _catmull(pts: Array, per_segment: int) -> Array:
	var out := []
	var n := pts.size()
	for i in n - 1:
		var p0: Vector3 = pts[max(i - 1, 0)]
		var p1: Vector3 = pts[i]
		var p2: Vector3 = pts[i + 1]
		var p3: Vector3 = pts[min(i + 2, n - 1)]
		for k in per_segment:
			var t := float(k) / per_segment
			out.append(0.5 * ((2.0 * p1) + (p2 - p0) * t + (2.0 * p0 - 5.0 * p1 + 4.0 * p2 - p3) * t * t
				+ (3.0 * p1 - p0 - 3.0 * p2 + p3) * t * t * t))
	out.append(pts[n - 1])
	return out


func _route_points(route: Dictionary) -> Array:
	var pts := []
	for p in route.points:
		pts.append(lon_lat(p[0], p[1]))
	if route.mode == "sea": # 海運：貼著海面走
		return _catmull(pts, 16).map(func(p: Vector3) -> Vector3: return p.normalized() * 1.004)
	var a: Vector3 = pts[0] # 其餘：拉高的弧線
	var b: Vector3 = pts[1]
	var angle := a.angle_to(b)
	var lift := 0.05 + 0.22 * (angle / PI)
	var steps: int = max(24, roundi(rad_to_deg(angle)))
	var out := []
	for i in steps + 1:
		var t := float(i) / steps
		var p := (a * sin((1.0 - t) * angle) + b * sin(t * angle)) / sin(angle)
		out.append(p.normalized() * (1.0 + lift * sin(PI * t)))
	return out


# 沿著一串點做出細管。回傳網格和總長度
func _tube(pts: Array, radius: float, sides: int = 6) -> Array:
	var lengths := [0.0]
	for i in range(1, pts.size()):
		lengths.append(lengths[i - 1] + pts[i].distance_to(pts[i - 1]))
	var total: float = lengths[-1]
	var verts := PackedVector3Array()
	var uvs := PackedVector2Array()
	var idx := PackedInt32Array()
	for i in pts.size():
		var p: Vector3 = pts[i]
		var tangent: Vector3 = (pts[min(i + 1, pts.size() - 1)] - pts[max(i - 1, 0)]).normalized()
		var side := tangent.cross(p).normalized()
		var up := side.cross(tangent)
		for j in sides + 1:
			var ang := TAU * j / sides
			verts.append(p + (side * cos(ang) + up * sin(ang)) * radius)
			uvs.append(Vector2(lengths[i] / total, float(j) / sides))
	for i in pts.size() - 1:
		for j in sides:
			var a := i * (sides + 1) + j
			var b := a + sides + 1
			idx.append_array([a, a + 1, b, a + 1, b + 1, b])
	return [_mesh(Mesh.PRIMITIVE_TRIANGLES, verts, uvs, idx), total]


func _build_routes_and_cities() -> void:
	for k in data.routes.size():
		var route: Dictionary = data.routes[k]
		var tube := _tube(_route_points(route), 0.0018 if route.mode == "sea" else 0.0022)
		var c: Array = data.colors[route.kind]
		var mat := _material("route", {
			"u_color": Vector3(c[0], c[1], c[2]), "u_repeat": max(1.0, tube[1] * 2.2), "u_phase": k * 0.37,
		}, 3)
		timed_mats.append(mat)
		_add(tube[0], mat)
	var dot := SphereMesh.new()
	dot.radius = 0.0075
	dot.height = 0.015
	dot.radial_segments = 12
	dot.rings = 8
	var dot_mat := _material("flat", {"u_color": Vector3(3.0, 2.4, 1.6)})
	for city in data.cities:
		var p := lon_lat(city.lon, city.lat, 1.006)
		_add(dot, dot_mat).position = p
		labels.append({"p": p, "name": city.name})


func _build_ui() -> void:
	var layer := CanvasLayer.new()
	add_child(layer)
	var root := Control.new()
	root.set_anchors_preset(Control.PRESET_FULL_RECT)
	root.mouse_filter = Control.MOUSE_FILTER_IGNORE
	var font := SystemFont.new() # 用作業系統內建的中文字型，不另外附字型檔
	font.font_names = PackedStringArray(["PingFang TC", "Microsoft JhengHei", "Noto Sans CJK TC", "WenQuanYi Zen Hei"])
	var theme := Theme.new()
	theme.default_font = font
	theme.default_font_size = 14
	root.theme = theme
	layer.add_child(root)

	for item in labels:
		var l := Label.new()
		l.text = item.name
		l.add_theme_color_override("font_shadow_color", Color(0, 0, 0, 0.9))
		l.add_theme_constant_override("shadow_outline_size", 4)
		root.add_child(l)
		item["node"] = l

	var title := Label.new()
	title.text = "蕃薯的博弈"
	title.add_theme_font_size_override("font_size", 22)
	title.position = Vector2(24, 16)
	root.add_child(title)
	var sub := Label.new()
	sub.text = "畫面技術驗證｜夜航地球｜Godot 版｜城市與航線為示意"
	sub.add_theme_font_size_override("font_size", 12)
	sub.modulate = Color(1, 1, 1, 0.65)
	sub.position = Vector2(24, 48)
	root.add_child(sub)

	hud = Label.new()
	hud.set_anchors_preset(Control.PRESET_TOP_RIGHT)
	hud.grow_horizontal = Control.GROW_DIRECTION_BEGIN
	hud.horizontal_alignment = HORIZONTAL_ALIGNMENT_RIGHT
	hud.position = Vector2(-24, 18)
	hud.add_theme_font_size_override("font_size", 13)
	root.add_child(hud)

	result_box = Label.new()
	result_box.set_anchors_preset(Control.PRESET_CENTER_RIGHT)
	result_box.grow_horizontal = Control.GROW_DIRECTION_BEGIN
	result_box.position = Vector2(-24, -160)
	result_box.add_theme_font_size_override("font_size", 12)
	result_box.visible = false
	root.add_child(result_box)

	var bar := HBoxContainer.new()
	bar.set_anchors_preset(Control.PRESET_BOTTOM_LEFT)
	bar.grow_vertical = Control.GROW_DIRECTION_BEGIN
	bar.position = Vector2(24, -24)
	bar.add_theme_constant_override("separation", 8)
	root.add_child(bar)
	for q in QUALITY:
		var b := _button(bar, "畫質 " + QUALITY[q].label, set_quality.bind(q))
		b.toggle_mode = true
		quality_buttons[q] = b
	dive_button = _button(bar, "俯衝到台灣", func() -> void:
		dive_target = 0.0 if dive_target > 0.0 else 1.0
		dive_button.text = "回到地球" if dive_target > 0.0 else "俯衝到台灣")
	var spin_button := _button(bar, "自動旋轉", func() -> void: spin = not spin)
	spin_button.toggle_mode = true
	spin_button.button_pressed = true
	_button(bar, "執行量測", start_bench)


func _button(parent: Node, text: String, action: Callable) -> Button:
	var b := Button.new()
	b.text = text
	b.focus_mode = Control.FOCUS_NONE
	b.custom_minimum_size = Vector2(0, 36)
	b.pressed.connect(action)
	parent.add_child(b)
	return b


func set_quality(q: String) -> void:
	quality = q
	var cfg: Dictionary = QUALITY[q]
	for k in quality_buttons:
		quality_buttons[k].set_pressed_no_signal(k == q)
	earth.mesh = make_sphere(1.0, cfg.segments, cfg.segments / 2)
	env.glow_enabled = cfg.glow
	get_viewport().msaa_3d = cfg.msaa
	_apply_resolution()
	if cfg.night == "8k" and not night_tex.has("8k"): # 分級載入：高畫質才載入 8K 燈光貼圖
		night_tex["8k"] = load_texture("earth_night_8k.jpg")
		tiering.night8kLoadMs = night_tex["8k"].get_meta("load_ms")
		tiering_pending = true
	earth_mat.set_shader_parameter("u_night", night_tex[cfg.night])


# 不管視窗多大，立體畫面都用畫質指定的高度來算圖
func _apply_resolution() -> void:
	var vp := get_viewport()
	vp.scaling_3d_mode = Viewport.SCALING_3D_MODE_BILINEAR
	vp.scaling_3d_scale = clampf(float(QUALITY[quality].height) / max(1, vp.size.y), 0.25, 2.0)


func render_size() -> Vector2i:
	var vp := get_viewport()
	return Vector2i((Vector2(vp.size) * vp.scaling_3d_scale).round())


func _place_camera() -> void:
	var d: Dictionary = data.dive
	var k := smoothstep(0.0, 1.0, dive)
	var dl := fposmod(d.lon - view.lon + 540.0, 360.0) - 180.0 # 走較短的經度方向
	camera.position = lon_lat(view.lon + dl * k, view.lat + (d.lat - view.lat) * k, view.dist + (d.distance - view.dist) * k)
	camera.look_at(Vector3.ZERO, Vector3.UP)
	veil_mat.set_shader_parameter("u_fade", pow(sin(PI * dive), 2.0))


func _unhandled_input(event: InputEvent) -> void:
	if event is InputEventMouseButton:
		if event.button_index == MOUSE_BUTTON_LEFT:
			dragging = event.pressed
		elif event.button_index == MOUSE_BUTTON_WHEEL_UP:
			view.dist = clampf(view.dist * 0.94, 1.5, 7.0)
		elif event.button_index == MOUSE_BUTTON_WHEEL_DOWN:
			view.dist = clampf(view.dist * 1.06, 1.5, 7.0)
	elif event is InputEventMouseMotion and dragging:
		view.lon -= event.relative.x * 0.2 * (view.dist / 3.3)
		view.lat = clampf(view.lat + event.relative.y * 0.2 * (view.dist / 3.3), -80.0, 80.0)


func _draw_frame(dt: float) -> void:
	time += dt
	for m in timed_mats:
		m.set_shader_parameter("u_time", time)
	if spin and not dragging and dive == 0.0:
		view.lon += dt * 1.2
	dive = clampf(dive + signf(dive_target - dive) * dt / data.dive.seconds, 0.0, 1.0)
	_place_camera()
	var vp := get_viewport()
	var canvas := vp.get_visible_rect().size
	for item in labels:
		var p: Vector3 = item.p
		var node: Label = item.node
		node.visible = (camera.position - p).dot(p) > 0.02 and dive < 0.2
		if node.visible:
			node.position = camera.unproject_position(p) / Vector2(vp.size) * canvas + Vector2(10, -11)


func _process(_delta: float) -> void:
	var now := Time.get_ticks_usec()
	var ms := (now - last_usec) / 1000.0
	last_usec = now
	if args.has("shot"):
		return
	_draw_frame(minf(ms, 100.0) / 1000.0)
	frames.append(ms)
	if frames.size() > 600:
		frames.remove_at(0)
	if tiering_pending: # 換上 8K 貼圖後的第一格花多久，代表上傳到顯示卡的停頓
		tiering.night8kFirstFrameMs = snappedf(ms, 0.1)
		tiering_pending = false
	if not bench.is_empty():
		_bench_tick(now, ms)
	if now - hud_at > 500000 and frames.size() > 10:
		hud_at = now
		var s := stats(frames)
		var size := render_size()
		hud.text = "畫質 %s　算圖 %d × %d\n平均 %.1f 格/秒（%.2f 毫秒）\n最慢 1%% %.1f 格/秒　最長 %.1f 毫秒\n繪製呼叫 %d　三角形 %s\n%s" % [
			QUALITY[quality].label, size.x, size.y, s.avgFps, s.avgMs, s.low1Fps, s.maxMs,
			RenderingServer.get_rendering_info(RenderingServer.RENDERING_INFO_TOTAL_DRAW_CALLS_IN_FRAME),
			String.num_int64(RenderingServer.get_rendering_info(RenderingServer.RENDERING_INFO_TOTAL_PRIMITIVES_IN_FRAME)),
			RenderingServer.get_video_adapter_name()]


func stats(list: PackedFloat64Array) -> Dictionary:
	var sorted := list.duplicate()
	sorted.sort()
	var n := sorted.size()
	var sum := 0.0
	for x in list:
		sum += x
	var worst := sorted.slice(int(n * 0.99))
	var worst_sum := 0.0
	for x in worst:
		worst_sum += x
	return {
		"frames": n, "avgFps": snappedf(1000.0 * n / sum, 0.1), "avgMs": snappedf(sum / n, 0.01),
		"low1Fps": snappedf(1000.0 * worst.size() / worst_sum, 0.1), "maxMs": snappedf(sorted[n - 1], 0.1),
	}


# 一串毫秒數的平均、第 99 百分位與最大值
func time_stats(list: PackedFloat64Array) -> Dictionary:
	if list.is_empty():
		return {}
	var sorted := list.duplicate()
	sorted.sort()
	var sum := 0.0
	for x in list:
		sum += x
	return {"avg": snappedf(sum / list.size(), 0.01), "p99": snappedf(sorted[int((sorted.size() - 1) * 0.99)], 0.01),
		"max": snappedf(sorted[-1], 0.01)}


# 量測流程與網頁版相同：暖機 3 秒，環繞 10 秒，俯衝、停留、拉回
func start_bench() -> void:
	spin = true
	dive_target = 0.0
	result_box.visible = false
	if args.has("uncapped"):
		DisplayServer.window_set_vsync_mode(DisplayServer.VSYNC_DISABLED)
		Engine.max_fps = 0
	# 顯示晶片每格實際花的時間不受格率上限影響，用來看真正的餘裕
	RenderingServer.viewport_set_measure_render_time(get_viewport().get_viewport_rid(), true)
	bench = {"t0": Time.get_ticks_usec(), "orbit": PackedFloat64Array(), "dive": PackedFloat64Array(),
		"orbit_gpu": PackedFloat64Array(), "dive_gpu": PackedFloat64Array(), "orbit_cpu": PackedFloat64Array()}


func _bench_tick(now: int, ms: float) -> void:
	var t: float = (now - bench.t0) / 1000000.0
	var d: float = data.dive.seconds
	var rid := get_viewport().get_viewport_rid()
	var gpu_ms := RenderingServer.viewport_get_measured_render_time_gpu(rid)
	if t > 3.0 and t <= 13.0:
		bench.orbit.append(ms)
		bench.orbit_gpu.append(gpu_ms)
		bench.orbit_cpu.append(RenderingServer.viewport_get_measured_render_time_cpu(rid) + RenderingServer.get_frame_setup_time_cpu())
	if t > 13.0:
		bench.dive.append(ms)
		bench.dive_gpu.append(gpu_ms)
		dive_target = 1.0 if t < 13.0 + d + 2.0 else 0.0
	if t > 13.0 + 2.0 * d + 3.0:
		var size := render_size()
		var result := {
			"engine": "Godot " + Engine.get_version_info().string,
			"renderer": String(ProjectSettings.get_setting("rendering/renderer/rendering_method")) + " / " + RenderingServer.get_current_rendering_driver_name(),
			"quality": quality, "render": "%dx%d" % [size.x, size.y], "gpu": RenderingServer.get_video_adapter_name(),
			"vsync": DisplayServer.window_get_vsync_mode() != DisplayServer.VSYNC_DISABLED,
			"orbit": stats(bench.orbit), "transition": stats(bench.dive), "tiering": tiering,
			"gpuMs": {"orbit": time_stats(bench.orbit_gpu), "transition": time_stats(bench.dive_gpu)},
			"cpuRenderMs": time_stats(bench.orbit_cpu),
			"videoMemMB": snappedf(RenderingServer.get_rendering_info(RenderingServer.RENDERING_INFO_VIDEO_MEM_USED) / 1048576.0, 0.1),
			"staticMemMB": snappedf(OS.get_static_memory_usage() / 1048576.0, 0.1),
		}
		bench = {}
		var text := JSON.stringify(result, "  ")
		print(text)
		var f := FileAccess.open(args.get("out", "user://bench.json"), FileAccess.WRITE)
		if f:
			f.store_string(text)
			f.close()
		result_box.text = text
		result_box.visible = true
		if args.has("quit"):
			get_tree().quit()


# 自動檢查用：畫指定的一格，存成圖片後結束
func _shot() -> void:
	view = {"lon": float(args.get("lon", view.lon)), "lat": float(args.get("lat", view.lat)), "dist": float(args.get("dist", view.dist))}
	spin = false
	dive = float(args.get("dive", "0"))
	dive_target = dive
	time = float(args.get("time", "2"))
	_draw_frame(0.0)
	for i in 4:
		await RenderingServer.frame_post_draw
	get_viewport().get_texture().get_image().save_png(args.shot)
	print("draw calls ", RenderingServer.get_rendering_info(RenderingServer.RENDERING_INFO_TOTAL_DRAW_CALLS_IN_FRAME),
		" render ", render_size(), " driver ", RenderingServer.get_current_rendering_driver_name())
	get_tree().quit()
