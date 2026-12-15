from math import pi
from pathlib import Path
import sys

import glfw
import imageio.v2 as imageio
import moderngl
import numpy as np

from plyfile import PlyData
from scipy.spatial.transform import Rotation

scene = PlyData.read(sys.argv[1])
v = scene["vertex"].data

def columns(*names):
    return np.column_stack([v[name] for name in names])

xyz = columns("x", "y", "z")
alpha = 1 / (1 + np.exp(-np.clip(v["opacity"], -80, 80)))
indices = np.flatnonzero((xyz[:, 2] > 0.01) & (alpha > 1 / 255))
indices = indices[np.argsort(-xyz[indices, 2], kind="stable")]
xyz = xyz[indices]
quaternion = columns("rot_1", "rot_2", "rot_3", "rot_0")[indices]
size = np.exp(columns("scale_0", "scale_1", "scale_2")[indices])
axes = Rotation.from_quat(quaternion).as_matrix().astype("f4") * size[:, None, :]
cov = axes @ axes.transpose(0, 2, 1)
rgb = np.clip(0.5 + 0.28209479177387814 * columns("f_dc_0", "f_dc_1", "f_dc_2")[indices], 0, 1)
rgb = np.where(rgb <= 0.04045, rgb / 12.92, ((rgb + 0.055) / 1.055) ** 2.4)
vertices = np.column_stack((xyz, cov[:, 0, 0], cov[:, 0, 1], cov[:, 0, 2],
                            cov[:, 1, 1], cov[:, 1, 2], cov[:, 2, 2], rgb, alpha[indices]))
source_w, source_h = map(int, scene["image_size"].data["image_size"])
focal = float(scene["intrinsic"].data["intrinsic"][0])
scale = 1280 / max(source_w, source_h)
width = max(2, round(source_w * scale / 2) * 2)
height = max(2, round(source_h * scale / 2) * 2)
assert glfw.init(), "无法初始化 GLFW"
glfw.window_hint(glfw.VISIBLE, glfw.FALSE)
glfw.window_hint(glfw.CONTEXT_VERSION_MAJOR, 3)
glfw.window_hint(glfw.CONTEXT_VERSION_MINOR, 3)
glfw.window_hint(glfw.OPENGL_PROFILE, glfw.OPENGL_CORE_PROFILE)
window = glfw.create_window(64, 64, "Gaussian rendering", None, None)
assert window, "无法创建 OpenGL 3.3 上下文"
glfw.make_context_current(window)
ctx = moderngl.create_context()
print(ctx.info["GL_RENDERER"], len(vertices), flush=True)
program = ctx.program(vertex_shader="""
#version 330
uniform vec2 viewport;
uniform vec2 focal;
uniform vec2 eye;
uniform vec2 convergence;
in vec2 quad;
in vec3 mean;
in vec3 sigma_a;
in vec3 sigma_b;
in vec4 rgba;
out vec2 gaussian;
out vec4 color;
void main() {
    vec3 p = mean - vec3(eye, 0);
    vec2 d = p.xy / p.z;
    vec3 jx = vec3(1, 0, -d.x) * (focal.x / p.z);
    vec3 jy = vec3(0, 1, -d.y) * (focal.y / p.z);
    mat3 cov = mat3(sigma_a, vec3(sigma_a.y, sigma_b.xy),
                    vec3(sigma_a.z, sigma_b.yz));
    float a = dot(jx, cov * jx) + 0.08;
    float b = dot(jx, cov * jy);
    float c = dot(jy, cov * jy) + 0.08;
    float l = sqrt(a);
    vec2 shift = vec2(l * quad.x, (b/l) * quad.x + sqrt(max(c-b*b/a, 0.05)) * quad.y);
    vec2 pixel = d * focal + convergence + shift;
    gl_Position = vec4(2 * pixel / viewport * vec2(1,-1), 0, 1);
    gaussian = quad;
    color = rgba;
}
""", fragment_shader="""
#version 330
in vec2 gaussian;
in vec4 color;
out vec4 output_color;
void main() {
    float distance2 = dot(gaussian, gaussian);
    float weight = min(0.995, color.a * exp(-0.5 * distance2));
    if (distance2 > 10.24 || weight < 1.0 / 255.0) discard;
    output_color = vec4(color.rgb * weight, weight);
}
""")
gamma = ctx.program(vertex_shader="""
#version 330
out vec2 uv;
void main() {
    vec2 p = vec2((gl_VertexID << 1) & 2, gl_VertexID & 2);
    gl_Position = vec4(p * 2 - 1, 0, 1);
    uv = p;
}
""", fragment_shader="""
#version 330
uniform sampler2D linear_image;
in vec2 uv;
out vec4 color;
void main() {
    vec3 v = max(texture(linear_image, uv).rgb, 0);
    color = vec4(mix(12.92 * v, 1.055 * pow(v, vec3(1.0/2.4)) - 0.055,
                     greaterThan(v, vec3(0.0031308))), 1);
}
""")
quad = ctx.buffer(np.array([[-3.2, -3.2], [3.2, -3.2], [-3.2, 3.2], [3.2, 3.2]], dtype="f4"))
data = ctx.buffer(vertices.astype("f4").tobytes())
mesh = ctx.vertex_array(program, [(quad, "2f", "quad"),
                                  (data, "3f 3f 3f 4f/i", "mean", "sigma_a", "sigma_b", "rgba")])
screen = ctx.vertex_array(gamma, [])
linear = ctx.texture((width, height), 4, dtype="f2")
linear.filter = (moderngl.NEAREST, moderngl.NEAREST)
framebuffer = ctx.framebuffer(color_attachments=[linear])
display = ctx.simple_framebuffer((width, height), components=4)
ctx.blend_func = moderngl.ONE, moderngl.ONE_MINUS_SRC_ALPHA
strength = float(sys.argv[3])
zoom = 1 + 0.065 * strength
fx, fy = focal * width / source_w * zoom, focal * height / source_h * zoom
program["viewport"].value = width, height
program["focal"].value = fx, fy
depth = np.percentile(xyz[:, 2], [10, 48, 88])
pivot = depth[1]
separation = 1 / depth[0] - 1 / depth[2]
amplitude = strength * min(pivot * 0.085, 30 / (fx * max(separation, 0.03)))
print("场景深度与相机移动幅度", depth, amplitude, flush=True)

def render(phase):
    x = amplitude * np.sin(phase)
    y = amplitude * 0.13 * np.sin(phase * 2)
    program["eye"].value = x, y
    program["convergence"].value = x * fx / pivot, y * fy / pivot
    framebuffer.use()
    ctx.clear(0, 0, 0, 0)
    ctx.enable(moderngl.BLEND)
    mesh.render(moderngl.TRIANGLE_STRIP, instances=len(vertices))
    display.use()
    ctx.disable(moderngl.BLEND)
    linear.use(0)
    screen.render(moderngl.TRIANGLES, vertices=3)
    return np.frombuffer(display.read(components=3, alignment=1), np.uint8).reshape(height, width, 3)[::-1].copy()

output = Path(sys.argv[2])
frame_count = round(float(sys.argv[4]) * 30)
with imageio.get_writer(output, fps=30, codec="libx264", macro_block_size=None, quality=8,
                        pixelformat="yuv420p", output_params=["-movflags", "+faststart"]) as writer:
    for index in range(frame_count):
        writer.append_data(render(2 * pi * index / frame_count))
        if (index + 1) % 5 == 0 or index + 1 == frame_count:
            print(f"帧 {index + 1}/{frame_count}", flush=True)
glfw.terminate()

