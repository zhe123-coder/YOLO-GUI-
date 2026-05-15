import tkinter as tk
from tkinter import ttk, filedialog, messagebox
import threading
import ctypes
import os
import sys
import yaml
from pathlib import Path


class YOLOTrainerGUI:
    def __init__(self, root):
        self.root = root
        self.root.title("YOLO 模型训练工具")
        self.root.geometry("850x780")
        self.root.resizable(True, True)
        self.root.minsize(750, 600)

        self.training_thread = None
        self._aborted = False
        self._thread_id = None

        self._build_ui()
        self._check_gpu()

    # ─── GPU 检测 ──────────────────────────────────────────

    def _check_gpu(self):
        try:
            import torch
            if torch.cuda.is_available():
                gpu_name = torch.cuda.get_device_name(0)
                gpu_count = torch.cuda.device_count()
                self.gpu_label.configure(
                    text=f"GPU: {gpu_name} (共 {gpu_count} 块)",
                    foreground="green"
                )
            else:
                self.gpu_label.configure(text="GPU: 未检测到 (使用 CPU)", foreground="orange")
        except Exception:
            self.gpu_label.configure(text="GPU: 未安装 torch，无法检测", foreground="gray")

    # ─── UI 构建 ───────────────────────────────────────────

    def _build_ui(self):
        canvas = tk.Canvas(self.root, highlightthickness=0)
        scrollbar = ttk.Scrollbar(self.root, orient=tk.VERTICAL, command=canvas.yview)
        scroll_frame = ttk.Frame(canvas)

        scroll_frame.bind(
            "<Configure>",
            lambda e: canvas.configure(scrollregion=canvas.bbox("all"))
        )
        canvas.create_window((0, 0), window=scroll_frame, anchor="nw", tags="inner")
        canvas.configure(yscrollcommand=scrollbar.set)

        def _on_mousewheel(event):
            canvas.yview_scroll(int(-1 * (event.delta / 120)), "units")
        canvas.bind_all("<MouseWheel>", _on_mousewheel)

        canvas.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)
        scrollbar.pack(side=tk.RIGHT, fill=tk.Y)

        main_frame = ttk.Frame(scroll_frame, padding=10)
        main_frame.pack(fill=tk.BOTH, expand=True)

        # 标题
        title_frame = ttk.Frame(main_frame)
        title_frame.pack(fill=tk.X, pady=(0, 8))
        ttk.Label(title_frame, text="YOLO 模型训练工具",
                  font=("Microsoft YaHei", 16, "bold")).pack(side=tk.LEFT)
        self.gpu_label = ttk.Label(title_frame, text="GPU: 检测中...", foreground="gray")
        self.gpu_label.pack(side=tk.RIGHT)

        # ── 数据目录 ──
        data_frame = ttk.LabelFrame(main_frame, text="训练数据", padding=8)
        data_frame.pack(fill=tk.X, pady=(0, 8))

        row = ttk.Frame(data_frame)
        row.pack(fill=tk.X)
        ttk.Label(row, text="数据目录:", width=14).pack(side=tk.LEFT)
        self.data_dir_var = tk.StringVar()
        ttk.Entry(row, textvariable=self.data_dir_var).pack(side=tk.LEFT, fill=tk.X, expand=True, padx=(5, 5))
        ttk.Button(row, text="浏览...", command=self._browse_data).pack(side=tk.RIGHT)
        ttk.Button(row, text="检测结构", command=self._detect_structure).pack(side=tk.RIGHT, padx=(0, 5))

        self.structure_label = ttk.Label(data_frame, text="", foreground="gray")
        self.structure_label.pack(anchor=tk.W, pady=(5, 0))

        # ── 类别配置 ──
        cls_frame = ttk.LabelFrame(main_frame, text="类别配置", padding=8)
        cls_frame.pack(fill=tk.X, pady=(0, 8))

        r1 = ttk.Frame(cls_frame)
        r1.pack(fill=tk.X, pady=(0, 5))
        ttk.Label(r1, text="类别数量:", width=14).pack(side=tk.LEFT)
        self.nc_var = tk.IntVar(value=1)
        ttk.Spinbox(r1, from_=1, to=1000, textvariable=self.nc_var, width=8,
                    command=self._on_nc_changed).pack(side=tk.LEFT)

        r2 = ttk.Frame(cls_frame)
        r2.pack(fill=tk.X)
        ttk.Label(r2, text="类别名称:", width=14).pack(side=tk.LEFT, anchor=tk.N)
        self.names_text = tk.Text(r2, height=2, font=("Microsoft YaHei", 9))
        self.names_text.pack(side=tk.LEFT, fill=tk.X, expand=True, padx=(5, 0))
        ttk.Label(r2, text="逗号分隔\n例: cat,dog,bird", foreground="gray",
                  font=("Microsoft YaHei", 8)).pack(side=tk.RIGHT, padx=(5, 0))

        # ── 任务类型 ──
        task_frame = ttk.LabelFrame(main_frame, text="任务类型", padding=8)
        task_frame.pack(fill=tk.X, pady=(0, 8))

        self.task_var = tk.StringVar(value="detect")
        tr = ttk.Frame(task_frame)
        tr.pack(fill=tk.X)
        ttk.Label(tr, text="任务:", width=14).pack(side=tk.LEFT)
        ttk.Radiobutton(tr, text="目标检测 (detect)", variable=self.task_var, value="detect").pack(side=tk.LEFT, padx=(0, 15))
        ttk.Radiobutton(tr, text="分类 (classify)", variable=self.task_var, value="classify").pack(side=tk.LEFT)

        # ── 模型保存 ──
        save_frame = ttk.LabelFrame(main_frame, text="模型保存", padding=8)
        save_frame.pack(fill=tk.X, pady=(0, 8))

        row2 = ttk.Frame(save_frame)
        row2.pack(fill=tk.X)
        ttk.Label(row2, text="保存目录:", width=14).pack(side=tk.LEFT)
        self.save_path_var = tk.StringVar(value=str(Path.home() / "yolo_models"))
        ttk.Entry(row2, textvariable=self.save_path_var).pack(side=tk.LEFT, fill=tk.X, expand=True, padx=(5, 5))
        ttk.Button(row2, text="浏览...", command=self._browse_save).pack(side=tk.RIGHT)

        # ── 训练参数 ──
        param_frame = ttk.LabelFrame(main_frame, text="训练参数", padding=8)
        param_frame.pack(fill=tk.X, pady=(0, 8))

        grid = ttk.Frame(param_frame)
        grid.pack(fill=tk.X)

        # Row 0 — 模型大小
        ttk.Label(grid, text="模型大小:", width=14).grid(row=0, column=0, sticky=tk.W, pady=3)
        self.model_var = tk.StringVar(value="yolov8n")
        ttk.Combobox(grid, textvariable=self.model_var, state="readonly", width=18,
                     values=["yolov8n", "yolov8s", "yolov8m", "yolov8l", "yolov8x",
                             "yolo11n", "yolo11s", "yolo11m", "yolo11l", "yolo11x"]
                     ).grid(row=0, column=1, sticky=tk.W, pady=3)

        # Row 1 — Epochs
        ttk.Label(grid, text="Epochs:", width=14).grid(row=1, column=0, sticky=tk.W, pady=3)
        self.epochs_var = tk.IntVar(value=100)
        ttk.Spinbox(grid, from_=1, to=1000, textvariable=self.epochs_var, width=20).grid(row=1, column=1, sticky=tk.W, pady=3)

        # Row 2 — Batch Size
        ttk.Label(grid, text="Batch Size:", width=14).grid(row=2, column=0, sticky=tk.W, pady=3)
        self.batch_var = tk.IntVar(value=16)
        ttk.Spinbox(grid, from_=1, to=256, textvariable=self.batch_var, width=20).grid(row=2, column=1, sticky=tk.W, pady=3)

        # Row 3 — Image Size
        ttk.Label(grid, text="Image Size:", width=14).grid(row=3, column=0, sticky=tk.W, pady=3)
        self.imgsz_var = tk.IntVar(value=640)
        ttk.Spinbox(grid, from_=32, to=2048, increment=32, textvariable=self.imgsz_var, width=20).grid(row=3, column=1, sticky=tk.W, pady=3)

        # Row 4 — Device
        ttk.Label(grid, text="Device:", width=14).grid(row=4, column=0, sticky=tk.W, pady=3)
        self.device_var = tk.StringVar(value="auto")
        ttk.Combobox(grid, textvariable=self.device_var, state="readonly", width=18,
                     values=["auto", "cpu", "0", "1", "0,1"]).grid(row=4, column=1, sticky=tk.W, pady=3)

        # Row 5 — Workers
        ttk.Label(grid, text="Workers:", width=14).grid(row=5, column=0, sticky=tk.W, pady=3)
        self.workers_var = tk.IntVar(value=8)
        ttk.Spinbox(grid, from_=0, to=32, textvariable=self.workers_var, width=20).grid(row=5, column=1, sticky=tk.W, pady=3)

        # ── 进度条 ──
        self.progress_var = tk.DoubleVar(value=0)
        self.progress_bar = ttk.Progressbar(main_frame, variable=self.progress_var, maximum=100)
        self.progress_bar.pack(fill=tk.X, pady=(5, 3))
        self.progress_label = ttk.Label(main_frame, text="就绪", foreground="gray")
        self.progress_label.pack(anchor=tk.W)

        # ── 按钮 ──
        btn_frame = ttk.Frame(main_frame)
        btn_frame.pack(fill=tk.X, pady=(5, 3))
        self.start_btn = ttk.Button(btn_frame, text="开始训练", command=self._start_training)
        self.start_btn.pack(side=tk.LEFT, padx=(0, 8))
        self.stop_btn = ttk.Button(btn_frame, text="停止", command=self._stop_training, state=tk.DISABLED)
        self.stop_btn.pack(side=tk.LEFT)

        # ── 日志 ──
        log_frame = ttk.LabelFrame(main_frame, text="训练日志", padding=5)
        log_frame.pack(fill=tk.BOTH, expand=True, pady=(5, 0))

        self.log_text = tk.Text(log_frame, wrap=tk.WORD, font=("Consolas", 9),
                                bg="#1e1e1e", fg="#d4d4d4",
                                insertbackground="white", state=tk.DISABLED, height=10)
        scroll = ttk.Scrollbar(log_frame, orient=tk.VERTICAL, command=self.log_text.yview)
        self.log_text.configure(yscrollcommand=scroll.set)
        self.log_text.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)
        scroll.pack(side=tk.RIGHT, fill=tk.Y)

        self.log_text.tag_configure("info", foreground="#d4d4d4")
        self.log_text.tag_configure("warn", foreground="#e5c07b")
        self.log_text.tag_configure("error", foreground="#e06c75")
        self.log_text.tag_configure("success", foreground="#98c379")

    # ─── 目录选择 ──────────────────────────────────────────

    def _browse_data(self):
        path = filedialog.askdirectory(title="选择训练数据目录")
        if path:
            self.data_dir_var.set(path)
            self._detect_structure()

    def _browse_save(self):
        path = filedialog.askdirectory(title="选择模型保存目录")
        if path:
            self.save_path_var.set(path)

    # ─── 自动检测目录结构 ──────────────────────────────────

    def _detect_structure(self):
        data_dir = self.data_dir_var.get().strip()
        if not data_dir or not os.path.isdir(data_dir):
            return

        info_parts = []

        for yaml_name in ("data.yaml", "data.yml", "dataset.yaml", "dataset.yml"):
            yaml_path = os.path.join(data_dir, yaml_name)
            if os.path.isfile(yaml_path):
                info_parts.append(f"找到 {yaml_name}")
                try:
                    with open(yaml_path, "r", encoding="utf-8") as f:
                        cfg = yaml.safe_load(f)
                    if "nc" in cfg:
                        self.nc_var.set(cfg["nc"])
                        self._on_nc_changed()
                    if "names" in cfg and isinstance(cfg["names"], list):
                        self.names_text.delete(1.0, tk.END)
                        self.names_text.insert(1.0, ",".join(str(n) for n in cfg["names"]))
                except Exception:
                    pass
                break
        else:
            info_parts.append("未找到 data.yaml (将自动生成)")

        items = os.listdir(data_dir)
        has_train = "train" in items and os.path.isdir(os.path.join(data_dir, "train"))
        has_val = "val" in items and os.path.isdir(os.path.join(data_dir, "val"))

        if has_train and has_val:
            train_items = os.listdir(os.path.join(data_dir, "train"))
            if "images" in train_items:
                info_parts.append("检测到 YOLO格式: train/images + val/images")
            else:
                subdirs = [d for d in train_items if os.path.isdir(os.path.join(data_dir, "train", d))]
                if subdirs:
                    info_parts.append(f"检测到分类结构: train下 {len(subdirs)} 个子目录")
                    self.nc_var.set(len(subdirs))
                    self._on_nc_changed()
                    self.names_text.delete(1.0, tk.END)
                    self.names_text.insert(1.0, ",".join(sorted(subdirs)))
                    self.task_var.set("classify")
                else:
                    n_imgs = len([f for f in train_items
                                  if f.lower().endswith((".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"))])
                    info_parts.append(f"train 下 {n_imgs} 张图片")
            val_items = os.listdir(os.path.join(data_dir, "val")) if has_val else []
            if val_items and "images" not in val_items:
                val_subdirs = [d for d in val_items if os.path.isdir(os.path.join(data_dir, "val", d))]
                if val_subdirs:
                    info_parts.append(f"val 下 {len(val_subdirs)} 个子目录")
        else:
            imgs = [f for f in items
                    if f.lower().endswith((".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"))]
            if imgs:
                info_parts.append(f"根目录下 {len(imgs)} 张图片")

        self.structure_label.configure(text=" | ".join(info_parts))

    # ─── 类别数量变化 ──────────────────────────────────────

    def _on_nc_changed(self):
        try:
            n = int(self.nc_var.get())
            self.names_text.configure(height=max(2, min(8, n // 5 + 1)))
        except Exception:
            pass

    # ─── 日志 ──────────────────────────────────────────────

    def _log(self, msg, tag="info"):
        if self._aborted:
            return
        self.log_text.configure(state=tk.NORMAL)
        self.log_text.insert(tk.END, msg + "\n", tag)
        self.log_text.see(tk.END)
        self.log_text.configure(state=tk.DISABLED)

    def _log_info(self, msg):
        self._log(msg, "info")

    def _log_warn(self, msg):
        self._log(msg, "warn")

    def _log_error(self, msg):
        self._log(msg, "error")

    def _log_success(self, msg):
        self._log(msg, "success")

    # ─── 启动 / 停止 ───────────────────────────────────────

    def _start_training(self):
        data_dir = self.data_dir_var.get().strip()
        save_dir = self.save_path_var.get().strip()

        if not data_dir:
            messagebox.showerror("错误", "请选择训练数据目录")
            return
        if not os.path.isdir(data_dir):
            messagebox.showerror("错误", f"目录不存在:\n{data_dir}")
            return

        names_raw = self.names_text.get(1.0, tk.END).strip()
        if not names_raw:
            messagebox.showerror("错误", "请输入类别名称（逗号分隔）")
            return
        class_names = [n.strip() for n in names_raw.split(",") if n.strip()]
        nc = len(class_names)
        self.nc_var.set(nc)

        task = self.task_var.get()

        data_yaml = self._get_or_create_yaml(data_dir, class_names, task)
        if data_yaml is None:
            return

        os.makedirs(save_dir, exist_ok=True)

        self._aborted = False
        self._thread_id = None
        self.start_btn.configure(state=tk.DISABLED)
        self.stop_btn.configure(state=tk.NORMAL)
        self.progress_var.set(0)
        self.progress_label.configure(text="正在初始化...")
        self.log_text.configure(state=tk.NORMAL)
        self.log_text.delete(1.0, tk.END)
        self.log_text.configure(state=tk.DISABLED)

        model_name = self.model_var.get()
        params = {
            "data": data_yaml,
            "model_name": model_name,
            "save_dir": save_dir,
            "epochs": self.epochs_var.get(),
            "batch": self.batch_var.get(),
            "imgsz": self.imgsz_var.get(),
            "device": self.device_var.get(),
            "workers": self.workers_var.get(),
            "task": task,
            "nc": nc,
            "names": class_names,
        }

        self.training_thread = threading.Thread(target=self._train, args=(params,), daemon=True)
        self.training_thread.start()

    def _get_or_create_yaml(self, data_dir, class_names, task):
        for yaml_name in ("data.yaml", "data.yml", "dataset.yaml", "dataset.yml"):
            yaml_path = os.path.join(data_dir, yaml_name)
            if os.path.isfile(yaml_path):
                try:
                    with open(yaml_path, "r", encoding="utf-8") as f:
                        cfg = yaml.safe_load(f) or {}
                except Exception:
                    cfg = {}
                cfg["nc"] = len(class_names)
                cfg["names"] = class_names
                with open(yaml_path, "w", encoding="utf-8") as f:
                    yaml.dump(cfg, f, allow_unicode=True, default_flow_style=False)
                self._log_info(f"使用已有配置: {yaml_path}")
                return yaml_path

        items = os.listdir(data_dir)
        has_train = "train" in items and os.path.isdir(os.path.join(data_dir, "train"))
        has_val = "val" in items and os.path.isdir(os.path.join(data_dir, "val"))

        if task == "classify":
            if not has_train:
                messagebox.showerror("错误", "分类任务需要 train/ 目录\n目录结构: data_dir/train/类别名/图片")
                return None
            cfg = {
                "path": data_dir,
                "train": "train",
                "val": "val" if has_val else "train",
                "nc": len(class_names),
                "names": class_names,
            }
        else:
            train_img = os.path.join(data_dir, "train", "images")
            val_img = os.path.join(data_dir, "val", "images")
            if has_train and os.path.isdir(train_img):
                cfg = {
                    "path": data_dir,
                    "train": "train/images",
                    "val": "val/images" if os.path.isdir(val_img) else "train/images",
                    "nc": len(class_names),
                    "names": class_names,
                }
            elif has_train:
                messagebox.showwarning("提示",
                    "检测任务需要 YOLO 格式目录:\n"
                    "  data_dir/\n"
                    "    train/images/  (图片)\n"
                    "    train/labels/  (标注)\n"
                    "    val/images/\n"
                    "    val/labels/\n\n"
                    "将尝试使用 train/ 和 val/ 作为路径")
                cfg = {
                    "path": data_dir,
                    "train": "train",
                    "val": "val" if has_val else "train",
                    "nc": len(class_names),
                    "names": class_names,
                }
            else:
                messagebox.showerror("错误",
                    "无法识别目录结构，请确保目录格式正确:\n"
                    "  检测: data_dir/train/images/ + train/labels/\n"
                    "  分类: data_dir/train/类别名/\n"
                    "  或在目录下手动创建 data.yaml")
                return None

        yaml_path = os.path.join(data_dir, "data.yaml")
        with open(yaml_path, "w", encoding="utf-8") as f:
            yaml.dump(cfg, f, allow_unicode=True, default_flow_style=False)
        self._log_info(f"已自动生成: {yaml_path}")
        return yaml_path

    def _stop_training(self):
        """立即中止训练并恢复 UI"""
        self._aborted = True
        self._log_warn("[用户] 正在停止训练...")

        # 向训练线程注入 KeyboardInterrupt 使其退出
        if self._thread_id is not None:
            res = ctypes.pythonapi.PyThreadState_SetAsyncExc(
                ctypes.c_ulong(self._thread_id),
                ctypes.py_object(KeyboardInterrupt)
            )
            if res > 1:
                # 多线程状态异常，清理一下
                ctypes.pythonapi.PyThreadState_SetAsyncExc(
                    ctypes.c_ulong(self._thread_id), None
                )

        self._reset_ui("已停止", "orange")

    def _reset_ui(self, text, color):
        """恢复 UI 到可操作状态"""
        self.start_btn.configure(state=tk.NORMAL)
        self.stop_btn.configure(state=tk.DISABLED)
        self.progress_label.configure(text=text, foreground=color)

    # ─── 核心训练逻辑 ──────────────────────────────────────

    def _train(self, params):
        self._thread_id = threading.current_thread().ident

        try:
            from ultralytics import YOLO
        except ImportError:
            self._log_error("[错误] 未安装 ultralytics，请执行: pip install ultralytics")
            self.root.after(0, self._training_done, False)
            return

        self._log_info(f"任务: {params['task']} | 模型: {params['model_name']} | 类别数: {params['nc']}")
        self._log_info(f"类别: {', '.join(params['names'])}")
        self._log_info(f"数据: {params['data']}")
        self._log_info(f"保存: {params['save_dir']}")
        self._log_info(f"Epochs: {params['epochs']} | Batch: {params['batch']} | ImgSize: {params['imgsz']}")
        self._log_info(f"Device: {params['device']} | Workers: {params['workers']}")
        self._log_info("─" * 50)

        try:
            model = YOLO(f"{params['model_name']}.pt")
            self._log_info("预训练权重已加载")
        except Exception:
            self._log_warn("未找到预训练权重，从头训练")
            suffix = "-cls" if params["task"] == "classify" else ""
            model = YOLO(f"{params['model_name']}{suffix}.yaml")

        old_stdout, old_stderr = sys.stdout, sys.stderr

        class StreamRedirector:
            def __init__(self, outer, tag):
                self.outer = outer
                self.tag = tag
                self.buf = ""

            def write(self, s):
                self.buf += s
                if "\n" in self.buf:
                    lines = self.buf.split("\n")
                    self.buf = lines[-1]
                    for line in lines[:-1]:
                        if line.strip():
                            self.outer.root.after(0, self.outer._log, line.strip(), self.tag)

            def flush(self):
                if self.buf.strip():
                    self.outer.root.after(0, self.outer._log, self.buf.strip(), self.tag)
                    self.buf = ""

        sys.stdout = StreamRedirector(self, "info")
        sys.stderr = StreamRedirector(self, "error")

        try:
            results = model.train(
                data=params["data"],
                epochs=params["epochs"],
                batch=params["batch"],
                imgsz=params["imgsz"],
                device=params["device"],
                workers=params["workers"],
                project=params["save_dir"],
                name=params["model_name"],
                exist_ok=True,
                verbose=True,
            )
            self.root.after(0, self._training_done, True, results)
        except KeyboardInterrupt:
            self._log_warn("训练已被用户中断")
            self.root.after(0, self._training_done, False)
        except Exception as e:
            self._log_error(f"[异常] {e}")
            self.root.after(0, self._training_done, False)
        finally:
            sys.stdout, sys.stderr = old_stdout, old_stderr

    def _training_done(self, success, results=None):
        if self._aborted:
            return  # stop 按钮已经处理过 UI 重置
        if success and results:
            self.progress_var.set(100)
            best = Path(results.save_dir) / "weights" / "best.pt"
            self._log_success("─" * 50)
            self._log_success(f"训练完成! 最佳模型: {best}")
        self._reset_ui(
            "训练完成" if success else "训练失败",
            "green" if success else "red"
        )


def main():
    root = tk.Tk()
    YOLOTrainerGUI(root)
    root.mainloop()


if __name__ == "__main__":
    main()
