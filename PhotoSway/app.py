from collections import deque
import os
from pathlib import Path
from queue import Empty, Queue
import shutil
import subprocess
import sys
from tempfile import NamedTemporaryFile, TemporaryDirectory
from threading import Thread
import tkinter as tk
from tkinter import filedialog, messagebox, ttk

import cv2
from PIL import Image, ImageOps, ImageTk

APP = Path(__file__).resolve().parent
ROOT = APP.parent
WORK = ROOT / ".runtime"
SHARP_SOURCE = Path(os.environ.get("PHOTOSWAY_SHARP_SRC", ROOT / "ml-sharp" / "src")).resolve()
WEIGHTS = Path(os.environ.get("PHOTOSWAY_MODEL", ROOT / "models" / "weights.pt")).resolve()
STRENGTHS = {"轻微": 0.65, "标准": 1.0, "明显": 1.5}
PHOTO_TYPES = [("照片", "*.jpg *.jpeg *.png *.webp *.bmp *.tif *.tiff"), ("所有文件", "*.*")]
BACKGROUND = "#141922"
PANEL = "#212836"
MUTED = "#aebbd0"
WHITE = "#f5f8fd"
ACCENT = "#458aee"


class PhotoSway:
    def __init__(self, root):
        self.root = root
        self.source = None
        self.video = None
        self.preview = None
        self.player = None
        self.playing = False
        self.busy = False
        self.events = Queue()
        self.smoke = len(sys.argv) == 4 and sys.argv[1] == "--smoke"
        WORK.mkdir(exist_ok=True)
        self.scratch = TemporaryDirectory(prefix="photo-sway-", dir=WORK)
        self.job = Path(self.scratch.name)
        root.title("照片晃动")
        root.geometry("890x650")
        root.minsize(720, 570)
        root.configure(bg=BACKGROUND)
        root.protocol("WM_DELETE_WINDOW", self.close)

        style = ttk.Style(root)
        style.theme_use("clam")
        style.configure("Accent.TButton", background=ACCENT, foreground="#101b2b", padding=(17, 9))
        style.configure("Panel.TButton", background=PANEL, foreground=WHITE, padding=(13, 9))
        style.map("Accent.TButton", background=[("disabled", "#313b4d"), ("active", "#68a5ff")],
                  foreground=[("disabled", MUTED)])
        style.map("Panel.TButton", background=[("active", "#344156")], foreground=[("disabled", MUTED)])
        style.configure("Horizontal.TProgressbar", background=ACCENT, troughcolor=PANEL, borderwidth=0)
        style.configure("TCombobox", padding=4)

        outer = tk.Frame(root, bg=BACKGROUND, padx=24, pady=19)
        outer.pack(fill="both", expand=True)
        tk.Label(outer, text="照片晃动", font=("Microsoft YaHei UI", 21, "bold"),
                 fg=WHITE, bg=BACKGROUND).pack(anchor="w")
        self.canvas = tk.Label(outer, text="选择照片开始", font=("Microsoft YaHei UI", 13),
                               bg="#0c111a", fg=MUTED)
        self.canvas.pack(fill="both", expand=True, pady=(13, 10))
        self.canvas.bind("<Configure>", self.resize_preview)

        controls = tk.Frame(outer, bg=BACKGROUND)
        controls.pack(fill="x")
        self.choose = ttk.Button(controls, text="选择照片", command=self.select, style="Panel.TButton")
        self.choose.pack(side="left")
        self.strength = self.option(controls, "幅度", tuple(STRENGTHS), "标准")
        self.duration = self.option(controls, "时长", ("3 秒", "4 秒", "6 秒"), "4 秒")
        self.export = ttk.Button(controls, text="保存 MP4", command=self.save, style="Panel.TButton", state="disabled")
        self.export.pack(side="right")
        self.generate = ttk.Button(controls, text="生成预览", command=self.start, style="Accent.TButton", state="disabled")
        self.generate.pack(side="right", padx=8)
        self.toggle = ttk.Button(controls, text="暂停", command=self.toggle_play, style="Panel.TButton", state="disabled")
        self.toggle.pack(side="right")

        self.status = tk.StringVar(value="支持 JPG、PNG、WebP 等常见照片格式")
        tk.Label(outer, textvariable=self.status, font=("Microsoft YaHei UI", 10),
                 fg=MUTED, bg=BACKGROUND, anchor="w").pack(fill="x", pady=(8, 3))
        self.progress = ttk.Progressbar(outer, mode="determinate", maximum=100)
        self.progress.pack(fill="x")
        root.after(70, self.check_events)
        if self.smoke:
            self.load_photo(Path(sys.argv[2]))
            root.after(100, self.start)

    @staticmethod
    def option(parent, label, values, initial):
        tk.Label(parent, text=label, bg=BACKGROUND, fg=MUTED).pack(side="left", padx=(13, 5))
        field = ttk.Combobox(parent, values=values, width=5, state="readonly")
        field.set(initial)
        field.pack(side="left")
        return field

    def select(self):
        filename = filedialog.askopenfilename(parent=self.root, title="选择照片", filetypes=PHOTO_TYPES)
        if filename:
            self.load_photo(Path(filename))

    def load_photo(self, path):
        try:
            with Image.open(path) as original:
                photo = ImageOps.exif_transpose(original).convert("RGBA")
                matte = Image.new("RGBA", photo.size, "white")
                matte.alpha_composite(photo)
                photo = matte.convert("RGB")
                photo.thumbnail((2000, 2000), Image.Resampling.LANCZOS)
                if min(photo.size) < 16:
                    raise ValueError("照片的宽和高都需要至少 16 像素")
                photo.save(self.job / "input.jpg", quality=97)
        except (OSError, ValueError, Image.DecompressionBombError) as error:
            messagebox.showerror("无法打开照片", str(error), parent=self.root)
            return
        self.release_player()
        self.source = path
        self.video = None
        (self.job / "scene.ply").unlink(missing_ok=True)
        self.preview = photo
        self.draw_preview()
        self.generate.configure(state="normal")
        self.export.configure(state="disabled")
        self.progress["value"] = 0
        self.status.set(path.name)

    def draw_preview(self):
        if self.preview is None:
            return
        size = (self.canvas.winfo_width() - 4, self.canvas.winfo_height() - 4)
        if min(size) <= 0:
            return
        displayed = ImageOps.contain(self.preview, size, Image.Resampling.BILINEAR)
        self.tk_photo = ImageTk.PhotoImage(displayed)
        self.canvas.configure(image=self.tk_photo, text="")

    def resize_preview(self, _event):
        self.draw_preview()

    def start(self):
        if self.busy or self.source is None:
            return
        self.busy = True
        self.release_player()
        self.choose.configure(state="disabled")
        self.generate.configure(state="disabled")
        self.export.configure(state="disabled")
        self.progress["value"] = 0
        self.status.set("准备生成预览…")
        Thread(target=self.build, args=(STRENGTHS[self.strength.get()],
                                       self.duration.get().split()[0]), daemon=True).start()

    def build(self, strength, seconds):
        env = os.environ.copy()
        existing_paths = env.get("PYTHONPATH")
        env["PYTHONPATH"] = str(SHARP_SOURCE)
        if existing_paths:
            env["PYTHONPATH"] += os.pathsep + existing_paths
        env["PYTHONIOENCODING"] = "utf-8"
        env["MPLCONFIGDIR"] = str(WORK / "mpl")
        scene = self.job / "scene.ply"
        pending_scene = self.job / "pending.ply"
        pending_video = self.job / "preview.mp4"
        try:
            if not scene.is_file():
                if not (SHARP_SOURCE / "sharp" / "models").is_dir() or not WEIGHTS.is_file():
                    raise RuntimeError("缺少 SHARP 源码或模型权重，请按 README 的安装步骤准备文件。")
                self.events.put(("progress", 8, "正在加载 Apple SHARP…"))
                self.run_worker(env, "predict.py", WEIGHTS, self.job / "input.jpg", pending_scene)
                pending_scene.replace(scene)
            self.events.put(("progress", 65, "正在渲染晃动…"))
            self.run_worker(env, "render.py", scene, pending_video, strength, seconds)
            self.events.put(("done", pending_video))
        except (OSError, RuntimeError) as error:
            self.events.put(("error", str(error)))

    def run_worker(self, env, script, *args):
        messages = deque(maxlen=15)
        python = Path(sys.executable).with_name("python.exe")
        command = [str(python), "-u", str(APP / script), *map(str, args)]
        with subprocess.Popen(command, cwd=APP, env=env, stdout=subprocess.PIPE,
                              stderr=subprocess.STDOUT, encoding="utf-8", errors="replace",
                              creationflags=subprocess.CREATE_NO_WINDOW) as child:
            for line in child.stdout:
                messages.append(line.rstrip())
                if line.startswith("重建"):
                    self.events.put(("progress", 32, "正在重建 3D 场景…"))
                if line.startswith("写入"):
                    self.events.put(("progress", 55, "正在保存 3D 场景…"))
                if line.startswith("帧 "):
                    done, total = map(int, line.split()[1].split("/"))
                    self.events.put(("progress", 65 + 34 * done / total, f"正在渲染晃动 · {done}/{total} 帧"))
            if child.wait():
                raise RuntimeError("\n".join(messages))

    def check_events(self):
        try:
            while True:
                event, *values = self.events.get_nowait()
                if event == "progress":
                    self.progress["value"], label = values
                    self.status.set(label)
                    continue
                self.busy = False
                self.choose.configure(state="normal")
                self.generate.configure(state="normal")
                if event == "done":
                    self.video = values[0]
                    self.player = cv2.VideoCapture(str(self.video))
                    if not self.player.isOpened():
                        self.release_player()
                        self.fail("无法读取生成的视频")
                        continue
                    self.playing = True
                    self.export.configure(state="normal")
                    self.toggle.configure(text="暂停", state="normal")
                    self.status.set("预览已生成，可以保存 MP4")
                    self.progress["value"] = 100
                    self.step()
                    if self.smoke:
                        assert self.preview is not None and self.player.get(cv2.CAP_PROP_POS_FRAMES) == 1
                        self.save_to(Path(sys.argv[3]))
                        self.close()
                        return
                else:
                    self.fail(values[0])
        except Empty:
            self.root.after(70, self.check_events)

    def fail(self, detail):
        self.progress["value"] = 0
        self.status.set("生成失败，请查看错误信息")
        if self.smoke:
            print(detail, file=sys.stderr, flush=True)
            self.close()
            raise SystemExit(1)
        messagebox.showerror("生成失败", detail[-1800:], parent=self.root)

    def step(self):
        if self.player is None or not self.playing:
            return
        valid, frame = self.player.read()
        if not valid:
            self.player.set(cv2.CAP_PROP_POS_FRAMES, 0)
            valid, frame = self.player.read()
        if valid:
            self.preview = Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
            self.draw_preview()
            self.timer = self.root.after(30, self.step)

    def stop_timer(self):
        if hasattr(self, "timer"):
            self.root.after_cancel(self.timer)
            del self.timer

    def toggle_play(self):
        if self.playing:
            self.playing = False
            self.stop_timer()
            self.toggle.configure(text="播放")
        else:
            self.playing = True
            self.toggle.configure(text="暂停")
            self.step()

    def release_player(self):
        self.stop_timer()
        if self.player is not None:
            self.player.release()
        self.player = None
        self.playing = False
        self.toggle.configure(state="disabled")

    def save(self):
        filename = filedialog.asksaveasfilename(parent=self.root, title="保存晃动视频", defaultextension=".mp4",
                                                initialfile=f"{self.source.stem}-3D晃动.mp4",
                                                filetypes=[("MP4 视频", "*.mp4")])
        if filename:
            try:
                self.save_to(Path(filename))
            except OSError as error:
                messagebox.showerror("无法保存", str(error), parent=self.root)

    def save_to(self, destination):
        with NamedTemporaryFile(dir=destination.parent, suffix=".mp4", delete=False) as stream:
            temporary = Path(stream.name)
        try:
            shutil.copyfile(self.video, temporary)
            temporary.replace(destination)
        finally:
            temporary.unlink(missing_ok=True)
        self.status.set(f"已保存 · {destination.name}")

    def close(self):
        if self.busy:
            self.status.set("正在生成，请等待完成后关闭")
            return
        self.release_player()
        self.scratch.cleanup()
        self.root.destroy()


if __name__ == "__main__":
    root = tk.Tk()
    PhotoSway(root)
    root.mainloop()

