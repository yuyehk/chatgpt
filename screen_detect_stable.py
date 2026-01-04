import argparse
import time
import uuid
from dataclasses import dataclass
from typing import List, Tuple, Dict, Optional

import cv2
import numpy as np
from ultralytics import YOLO
import mss
import tkinter as tk
from tkinter import filedialog, messagebox, ttk
from tkinter import font as tkfont
import ctypes
from ctypes import wintypes
import os


@dataclass
class Track:
    """
    维护单个目标的跟踪状态，包含平滑后的框、类别、置信度和稳定/丢失计数
    """
    track_id: str
    cls_id: int
    cls_name: str
    bbox_xyxy: np.ndarray
    conf_ema: float
    stable_frames: int
    missed_frames: int
    color: Tuple[int, int, int]


def iou_xyxy(a: np.ndarray, b: np.ndarray) -> float:
    """
    计算两个 xyxy 格式边界框的 IoU
    参数:
        a: [x1, y1, x2, y2]
        b: [x1, y1, x2, y2]
    返回:
        IoU 值 [0,1]
    """
    ax1, ay1, ax2, ay2 = a
    bx1, by1, bx2, by2 = b
    inter_x1 = max(ax1, bx1)
    inter_y1 = max(ay1, by1)
    inter_x2 = min(ax2, bx2)
    inter_y2 = min(ay2, by2)
    inter_w = max(0.0, inter_x2 - inter_x1)
    inter_h = max(0.0, inter_y2 - inter_y1)
    inter_area = inter_w * inter_h
    area_a = max(0.0, (ax2 - ax1)) * max(0.0, (ay2 - ay1))
    area_b = max(0.0, (bx2 - bx1)) * max(0.0, (by2 - by1))
    union = area_a + area_b - inter_area
    if union <= 0.0:
        return 0.0
    return inter_area / union


def random_color(seed: Optional[int] = None) -> Tuple[int, int, int]:
    """
    生成一个随机但稳定的颜色，用于不同 track 的可视化
    参数:
        seed: 可选随机种子
    返回:
        BGR 颜色三元组
    """
    rng = np.random.RandomState(seed if seed is not None else None)
    return (int(rng.randint(0, 255)), int(rng.randint(0, 255)), int(rng.randint(0, 255)))


class StableScreenDetector:
    """
    屏幕实时检测与稳态标记控制器，提供检测、匹配、平滑与显示
    """
    def __init__(
        self,
        model_path: str,
        conf_threshold: float = 0.25,
        pre_conf: float = 0.05,
        iou_match_threshold: float = 0.3,
        ema_alpha: float = 0.6,
        min_stable_frames: int = 3,
        max_lost_frames: int = 5,
        memory_boost: float = 0.3,
        memory_iou: float = 0.5,
        use_memory: bool = True,
        empty_grace_frames: int = 120,
        classes: Optional[List[int]] = None,
        monitor_index: int = 1,
        downscale: float = 1.0,
        show_fps: bool = True,
        device: Optional[str] = None,
        overlay: bool = False,
        overlay_click_through: bool = False,
        label_bg: bool = True,
        show_control: bool = True,
        overlay_mode: str = "auto",
        overlay_alpha: float = 0.4,
        border_width: int = 2,
    ):
        """
        初始化检测器
        参数:
            model_path: YOLOv8 权重文件路径（.pt）
            conf_threshold: 检测置信度阈值
            pre_conf: 记忆增强前的宽松阈值，用于捕获低置信度候选
            iou_match_threshold: 跟踪匹配 IoU 阈值
            ema_alpha: 边界框与置信度的 EMA 平滑系数 [0,1]
            min_stable_frames: 新目标显示前所需的最小连续稳定帧数
            max_lost_frames: 目标消失后保留显示的最大丢失帧数
            memory_boost: 前后帧记忆增强系数，提升当前帧置信度
            memory_iou: 记忆匹配 IoU 阈值
            use_memory: 是否启用前后帧记忆增强
            empty_grace_frames: 当整帧无任何检测时的宽限帧数，期间不清空轨迹
            classes: 只保留的类别 id 列表，None 表示全部
            monitor_index: mss 屏幕索引，1 为主屏
            downscale: 捕获后缩放比例，<1 可加速
            show_fps: 是否在窗口左上角显示 FPS
            device: 推理设备，例如 'cuda:0' 或 'cpu'，None 由框架自行判定
            overlay: 是否叠加到桌面显示，而非窗口预览
            overlay_click_through: 叠加层是否启用点击穿透
            label_bg: 是否为标签绘制背景块
            show_control: 是否显示右下角控制浮窗
            overlay_mode: 叠加模式：auto/color-key/alpha
            overlay_alpha: alpha 模式下整窗透明度（0~1）
            border_width: 边框线宽（像素）
        """
        self.model = YOLO(model_path)
        self.conf_threshold = conf_threshold
        self.pre_conf = np.clip(pre_conf, 0.0, 1.0)
        self.iou_match_threshold = iou_match_threshold
        self.ema_alpha = np.clip(ema_alpha, 0.0, 1.0)
        self.min_stable_frames = max(1, int(min_stable_frames))
        self.max_lost_frames = max(1, int(max_lost_frames))
        self.memory_boost = float(memory_boost)
        self.memory_iou = np.clip(memory_iou, 0.0, 1.0)
        self.use_memory = bool(use_memory)
        self.empty_grace_frames = max(0, int(empty_grace_frames))
        self.classes = classes
        self.monitor_index = monitor_index
        self.downscale = max(0.2, float(downscale))
        self.show_fps = show_fps
        self.device = device
        self.overlay = overlay
        self.overlay_click_through = overlay_click_through
        self.label_bg = label_bg
        self.show_control = show_control
        self.overlay_mode = overlay_mode
        self.overlay_alpha = float(np.clip(overlay_alpha, 0.05, 1.0))
        self.border_width = max(1, int(border_width))

        self.tracks: Dict[str, Track] = {}
        self.cls_names = self.model.names if hasattr(self.model, "names") else {}
        self.sct = mss.mss()
        self._exit_requested = False
        self._paused = False
        self._overlay_root: Optional[tk.Tk] = None
        self._overlay_canvas: Optional[tk.Canvas] = None
        self._overlay_font: Optional[tkfont.Font] = None
        self._control_root: Optional[tk.Toplevel] = None
        self._control_click_var: Optional[tk.BooleanVar] = None
        self._control_pause_btn: Optional[ttk.Button] = None
        self._canvas_items: Dict[str, Dict[str, int]] = {}
        self._fps_item: Optional[int] = None
        self._empty_frame_count: int = 0
        self._control_border_var: Optional[tk.IntVar] = None

    def capture_frame(self) -> np.ndarray:
        """
        捕获屏幕图像为 BGR Numpy 数组
        返回:
            BGR 图像 (H,W,3)
        """
        monitor = self.sct.monitors[self.monitor_index]
        img = np.array(self.sct.grab(monitor))  # BGRA
        frame = cv2.cvtColor(img, cv2.COLOR_BGRA2BGR)
        if self.downscale != 1.0:
            new_w = int(frame.shape[1] * self.downscale)
            new_h = int(frame.shape[0] * self.downscale)
            frame = cv2.resize(frame, (new_w, new_h), interpolation=cv2.INTER_AREA)
        return frame

    def detect(self, frame: np.ndarray) -> List[Tuple[np.ndarray, int, float]]:
        """
        对当前帧进行 YOLOv8 检测
        参数:
            frame: BGR 图像
        返回:
            列表，元素为 (bbox_xyxy, cls_id, conf)；bbox 为 float ndarray
        """
        results = self.model.predict(
            source=frame,
            conf=self.pre_conf,
            device=self.device,
            verbose=False,
            imgsz=max(frame.shape[0], frame.shape[1]),
        )
        detections: List[Tuple[np.ndarray, int, float]] = []
        for r in results:
            boxes = r.boxes
            if boxes is None:
                continue
            xyxy = boxes.xyxy.cpu().numpy()
            cls = boxes.cls.cpu().numpy().astype(int)
            conf = boxes.conf.cpu().numpy()
            for b, c, s in zip(xyxy, cls, conf):
                if self.classes is not None and c not in self.classes:
                    continue
                detections.append((b.astype(np.float32), int(c), float(s)))
        return detections

    def _apply_temporal_conf_boost(self, detections: List[Tuple[np.ndarray, int, float]]) -> List[Tuple[np.ndarray, int, float]]:
        """
        对当前帧检测结果应用前后帧记忆增强，将上一帧对应轨迹的置信度按系数叠加到当前帧
        参数:
            detections: 当前帧候选检测 [(bbox, cls_id, conf)]
        返回:
            增强后的检测列表 [(bbox, cls_id, conf')]
        """
        if not self.use_memory or not self.tracks or self.memory_boost <= 0.0:
            return detections
        boosted: List[Tuple[np.ndarray, int, float]] = []
        for b, c, s in detections:
            best_iou = 0.0
            best_track: Optional[Track] = None
            for t in self.tracks.values():
                if t.cls_id != c:
                    continue
                iou = iou_xyxy(t.bbox_xyxy, b)
                if iou > best_iou:
                    best_iou = iou
                    best_track = t
            if best_track is not None and best_iou >= self.memory_iou:
                s = float(np.clip(s + self.memory_boost * best_track.conf_ema, 0.0, 1.0))
            boosted.append((b, c, s))
        return boosted

    def _match_and_update_tracks(self, detections: List[Tuple[np.ndarray, int, float]]) -> None:
        """
        将检测结果与已有轨迹进行匹配并更新平滑坐标与计数
        参数:
            detections: [(bbox, cls_id, conf)]
        返回:
            无，直接更新 self.tracks
        """
        # 空检测帧宽限：不推进丢失计数，防止整体闪灭
        if len(detections) == 0:
            self._empty_frame_count += 1
            if self._empty_frame_count <= self.empty_grace_frames:
                return
        else:
            self._empty_frame_count = 0

        # 现有轨迹列表
        track_ids = list(self.tracks.keys())
        matched_tracks = set()
        used_dets = set()

        # 贪心 IoU 匹配
        for di, (dbox, dcls, dconf) in enumerate(detections):
            best_iou = 0.0
            best_tid = None
            for tid in track_ids:
                if tid in matched_tracks:
                    continue
                t = self.tracks[tid]
                if t.cls_id != dcls:
                    continue
                iou = iou_xyxy(t.bbox_xyxy, dbox)
                if iou > best_iou:
                    best_iou = iou
                    best_tid = tid
            if best_tid is not None and best_iou >= self.iou_match_threshold:
                # 更新已有轨迹，EMA 平滑
                t = self.tracks[best_tid]
                t.bbox_xyxy = (self.ema_alpha * dbox) + ((1.0 - self.ema_alpha) * t.bbox_xyxy)
                t.conf_ema = (self.ema_alpha * dconf) + ((1.0 - self.ema_alpha) * t.conf_ema)
                t.stable_frames += 1
                t.missed_frames = 0
                matched_tracks.add(best_tid)
                used_dets.add(di)

        # 为未匹配的检测创建新轨迹
        for di, (dbox, dcls, dconf) in enumerate(detections):
            if di in used_dets:
                continue
            tid = str(uuid.uuid4())
            color = random_color()
            cls_name = self.cls_names.get(dcls, str(dcls))
            self.tracks[tid] = Track(
                track_id=tid,
                cls_id=dcls,
                cls_name=cls_name,
                bbox_xyxy=dbox.copy(),
                conf_ema=dconf,
                stable_frames=1,
                missed_frames=0,
                color=color,
            )

        # 对未匹配的轨迹增加丢失计数，并清理过期轨迹
        expired = []
        for tid in track_ids:
            if tid in matched_tracks:
                continue
            t = self.tracks[tid]
            t.missed_frames += 1
            if t.missed_frames > self.max_lost_frames:
                expired.append(tid)
        for tid in expired:
            self.tracks.pop(tid, None)

    def _draw_tracks(self, frame: np.ndarray) -> np.ndarray:
        """
        在图像上绘制符合稳态显示策略的轨迹框与标签
        参数:
            frame: BGR 图像
        返回:
            已绘制的 BGR 图像
        """
        for t in self.tracks.values():
            # 仅显示达到稳定帧数的轨迹；并允许短暂丢失仍显示
            if t.stable_frames < self.min_stable_frames and t.missed_frames == 0:
                continue
            x1, y1, x2, y2 = t.bbox_xyxy.astype(int)
            cv2.rectangle(frame, (x1, y1), (x2, y2), t.color, self.border_width)
            label = f"{t.cls_name} {t.conf_ema:.2f}"
            (tw, th), baseline = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2)
            cv2.rectangle(frame, (x1, y1 - th - baseline), (x1 + tw, y1), t.color, -1)
            cv2.putText(frame, label, (x1, y1 - baseline), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
        return frame

    def _is_remote_session(self) -> bool:
        """
        判断当前是否远程桌面会话
        返回:
            True 表示远程桌面会话
        """
        sess = os.environ.get("SESSIONNAME", "").upper()
        return sess.startswith("RDP") or "RDP" in sess

    def _init_overlay(self) -> None:
        """
        初始化桌面叠加透明窗口与画布
        返回:
            无
        """
        monitor = self.sct.monitors[self.monitor_index]
        self._overlay_root = tk.Tk()
        self._overlay_root.title("YOLOv8 Overlay")
        self._overlay_root.attributes("-topmost", True)
        self._overlay_root.overrideredirect(True)
        self._overlay_root.geometry(f"{monitor['width']}x{monitor['height']}+{monitor['left']}+{monitor['top']}")
        self._overlay_root.bind("<Escape>", lambda e: self._request_exit())
        self._overlay_canvas = tk.Canvas(self._overlay_root, width=monitor["width"], height=monitor["height"], bg="black", highlightthickness=0)
        self._overlay_canvas.pack(fill="both", expand=True)
        self._overlay_font = tkfont.Font(family="Segoe UI", size=11, weight="bold")
        # 选择叠加模式
        mode = self.overlay_mode
        if mode == "auto":
            mode = "alpha" if self._is_remote_session() else "color-key"
        if mode == "color-key":
            self._overlay_root.attributes("-transparentcolor", "black")
            try:
                self._apply_color_key()
            except Exception:
                pass
        elif mode == "alpha":
            # 整窗透明，远程桌面更兼容
            self._overlay_root.attributes("-alpha", self.overlay_alpha)
        # 可选点击穿透
        if self.overlay_click_through:
            try:
                self._apply_click_through(True)
            except Exception:
                pass

    def _apply_click_through(self, enabled: bool) -> None:
        """
        应用或取消叠加窗口点击穿透
        参数:
            enabled: True 启用穿透，False 取消穿透
        返回:
            无
        """
        if self._overlay_root is None:
            return
        hwnd = self._overlay_root.winfo_id()
        GWL_EXSTYLE = -20
        WS_EX_LAYERED = 0x00080000
        WS_EX_TRANSPARENT = 0x00000020
        user32 = ctypes.windll.user32
        # 读取当前扩展样式
        style = user32.GetWindowLongW(hwnd, GWL_EXSTYLE)
        if enabled:
            style |= WS_EX_LAYERED | WS_EX_TRANSPARENT
        else:
            style &= ~WS_EX_TRANSPARENT
            style |= WS_EX_LAYERED
        user32.SetWindowLongW(hwnd, GWL_EXSTYLE, style)

    def _apply_color_key(self) -> None:
        """
        设置颜色键透明，使用黑色作为透明色
        返回:
            无
        """
        if self._overlay_root is None:
            return
        hwnd = self._overlay_root.winfo_id()
        GWL_EXSTYLE = -20
        WS_EX_LAYERED = 0x00080000
        LWA_COLORKEY = 0x00000001
        LWA_ALPHA = 0x00000002
        user32 = ctypes.windll.user32
        style = user32.GetWindowLongW(hwnd, GWL_EXSTYLE)
        style |= WS_EX_LAYERED
        user32.SetWindowLongW(hwnd, GWL_EXSTYLE, style)
        SetLayeredWindowAttributes = ctypes.windll.user32.SetLayeredWindowAttributes
        SetLayeredWindowAttributes.argtypes = [wintypes.HWND, wintypes.COLORREF, wintypes.BYTE, wintypes.DWORD]
        SetLayeredWindowAttributes.restype = wintypes.BOOL
        colorkey = 0x000000  # black
        alpha = 255
        SetLayeredWindowAttributes(hwnd, colorkey, alpha, LWA_COLORKEY | LWA_ALPHA)

    def _request_exit(self) -> None:
        """
        请求退出主循环
        返回:
            无
        """
        self._exit_requested = True

    def _clear_overlay(self) -> None:
        """
        清空叠加层画布内容
        返回:
            无
        """
        if self._overlay_canvas is not None:
            self._overlay_canvas.delete("all")

    def _draw_tracks_overlay(self, fps_text: Optional[str] = None) -> None:
        """
        在桌面叠加层绘制稳定轨迹框与标签
        参数:
            fps_text: 可选的帧率显示文本
        返回:
            无
        """
        if self._overlay_canvas is None:
            return
        scale = 1.0 / self.downscale
        # 计算当前应显示的轨迹集合
        visible_ids = []
        for tid, t in self.tracks.items():
            if t.stable_frames < self.min_stable_frames and t.missed_frames == 0:
                continue
            visible_ids.append(tid)
            x1, y1, x2, y2 = (t.bbox_xyxy * scale).astype(int)
            color = "#%02x%02x%02x" % (t.color[2], t.color[1], t.color[0])  # BGR -> RGB hex
            label = f"{t.cls_name} {t.conf_ema:.2f}"
            # 计算标签背景大小
            tw = self._overlay_font.measure(label) if self._overlay_font is not None else len(label) * 8
            th = self._overlay_font.metrics("linespace") if self._overlay_font is not None else 14
            bx1 = x1
            by1 = max(0, y1 - th - 6)
            bx2 = x1 + tw + 12
            by2 = max(0, y1 - 2)
            # 创建或更新图形
            items = self._canvas_items.get(tid)
            if items is None:
                rect_id = self._overlay_canvas.create_rectangle(x1, y1, x2, y2, outline=color, width=self.border_width)
                bg_id = None
                if self.label_bg:
                    bg_id = self._overlay_canvas.create_rectangle(bx1, by1, bx2, by2, fill="#303030", outline="#303030", width=1)
                text_id = self._overlay_canvas.create_text(x1 + 6, max(0, y1 - 8), text=label, anchor="w", fill="white",
                                                          font=self._overlay_font if self._overlay_font is not None else ("Segoe UI", 11, "bold"))
                self._canvas_items[tid] = {"rect": rect_id, "text": text_id}
                if bg_id is not None:
                    self._canvas_items[tid]["bg"] = bg_id
            else:
                self._overlay_canvas.coords(items["rect"], x1, y1, x2, y2)
                self._overlay_canvas.itemconfig(items["rect"], width=self.border_width)
                if "bg" in items and self.label_bg:
                    self._overlay_canvas.coords(items["bg"], bx1, by1, bx2, by2)
                elif "bg" in items and not self.label_bg:
                    self._overlay_canvas.delete(items["bg"])
                    items.pop("bg", None)
                self._overlay_canvas.coords(items["text"], x1 + 6, max(0, y1 - 8))
                self._overlay_canvas.itemconfig(items["text"], text=label)
                # 同步颜色
                self._overlay_canvas.itemconfig(items["rect"], outline=color)
        # 删除不再可见的轨迹图形
        for tid in list(self._canvas_items.keys()):
            if tid not in visible_ids:
                items = self._canvas_items.pop(tid)
                for key in list(items.keys()):
                    try:
                        self._overlay_canvas.delete(items[key])
                    except Exception:
                        pass
        # FPS 文本
        if fps_text:
            if self._fps_item is None:
                self._fps_item = self._overlay_canvas.create_text(10, 20, text=fps_text, anchor="w", fill="lime",
                                                                  font=("Segoe UI", 12, "bold"))
            else:
                self._overlay_canvas.itemconfig(self._fps_item, text=fps_text)
        else:
            if self._fps_item is not None:
                try:
                    self._overlay_canvas.delete(self._fps_item)
                except Exception:
                    pass
                self._fps_item = None

    def _init_control_panel(self) -> None:
        """
        初始化右下角控制浮窗（暂停/退出/点击穿透切换）
        返回:
            无
        """
        if not self.overlay or not self.show_control:
            return
        if self._overlay_root is None:
            return
        monitor = self.sct.monitors[self.monitor_index]
        self._control_root = tk.Toplevel(self._overlay_root)
        self._control_root.title("控制")
        self._control_root.attributes("-topmost", True)
        self._control_root.resizable(False, False)
        width, height = 260, 140
        margin = 16
        x = monitor["left"] + monitor["width"] - width - margin
        y = monitor["top"] + monitor["height"] - height - margin
        self._control_root.geometry(f"{width}x{height}+{x}+{y}")

        frm = ttk.Frame(self._control_root, padding=10)
        frm.pack(fill="both", expand=True)
        state_label = ttk.Label(frm, text="状态：运行")
        state_label.pack(anchor="w")

        self._control_click_var = tk.BooleanVar(value=self.overlay_click_through)
        def on_click_through_toggle():
            val = bool(self._control_click_var.get())
            self.overlay_click_through = val
            self._apply_click_through(val)
        ttk.Checkbutton(frm, text="点击穿透", variable=self._control_click_var, command=on_click_through_toggle).pack(anchor="w", pady=(6, 6))

        btns = ttk.Frame(frm)
        btns.pack(fill="x", pady=(6, 0))
        def on_pause_resume():
            self._paused = not self._paused
            if self._paused:
                state_label.config(text="状态：暂停")
                if self._control_pause_btn is not None:
                    self._control_pause_btn.config(text="继续")
            else:
                state_label.config(text="状态：运行")
                if self._control_pause_btn is not None:
                    self._control_pause_btn.config(text="暂停")
        def on_exit():
            self._request_exit()
        self._control_pause_btn = ttk.Button(btns, text="暂停", command=on_pause_resume)
        self._control_pause_btn.pack(side="left", padx=6)
        ttk.Button(btns, text="退出", command=on_exit).pack(side="left", padx=6)

        # 边框线宽调节
        border_frm = ttk.Frame(frm)
        border_frm.pack(fill="x", pady=(8, 0))
        ttk.Label(border_frm, text="边框线宽").pack(side="left")
        self._control_border_var = tk.IntVar(value=self.border_width)
        def on_border_change():
            try:
                bw = int(self._control_border_var.get())
            except Exception:
                bw = self.border_width
            self.border_width = max(1, bw)
            # 即时更新现有轨迹边框宽度
            for items in self._canvas_items.values():
                try:
                    self._overlay_canvas.itemconfig(items["rect"], width=self.border_width)
                except Exception:
                    pass
        self._control_border_var.trace_add("write", lambda *args: on_border_change())
        ttk.Spinbox(border_frm, from_=1, to=10, textvariable=self._control_border_var, width=6, command=on_border_change).pack(side="left", padx=8)

        # 关闭控制窗仅隐藏，不退出
        def on_close():
            try:
                self._control_root.withdraw()
            except Exception:
                pass
        self._control_root.protocol("WM_DELETE_WINDOW", on_close)

    def run(self) -> None:
        """
        主循环：采集屏幕、检测、更新轨迹、绘制并显示
        返回:
            无
        """
        if self.overlay:
            self._init_overlay()
            if self.show_control:
                self._init_control_panel()
        else:
            cv2.namedWindow("YOLOv8 Screen Detect (Stable)", cv2.WINDOW_NORMAL)
        last_time = time.time()
        fps = 0.0
        while True:
            if not self._paused:
                frame = self.capture_frame()
                detections = self.detect(frame)
                detections = self._apply_temporal_conf_boost(detections)
                detections = [d for d in detections if d[2] >= self.conf_threshold]
                self._match_and_update_tracks(detections)
            if self.overlay:
                now = time.time()
                dt = now - last_time
                last_time = now
                if dt > 0:
                    fps = 0.9 * fps + 0.1 * (1.0 / dt) if fps > 0 else (1.0 / dt)
                fps_text = f"FPS: {fps:.1f}" if self.show_fps else None
                self._draw_tracks_overlay(fps_text=fps_text)
                try:
                    if self._overlay_root is not None:
                        self._overlay_root.update_idletasks()
                        self._overlay_root.update()
                except tk.TclError:
                    break
                if self._exit_requested:
                    break
                continue

            vis = self._draw_tracks(frame)

            if self.show_fps:
                now = time.time()
                dt = now - last_time
                last_time = now
                if dt > 0:
                    fps = 0.9 * fps + 0.1 * (1.0 / dt) if fps > 0 else (1.0 / dt)
                cv2.putText(vis, f"FPS: {fps:.1f}", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 255, 0), 2)

            cv2.imshow("YOLOv8 Screen Detect (Stable)", vis)
            key = cv2.waitKey(1) & 0xFF
            if key == ord('q') or key == 27:
                break

        if self.overlay:
            try:
                if self._overlay_root is not None:
                    self._overlay_root.destroy()
            except Exception:
                pass
        else:
            cv2.destroyAllWindows()


def parse_args() -> argparse.Namespace:
    """
    解析命令行参数
    返回:
        参数命名空间
    """
    parser = argparse.ArgumentParser(description="实时屏幕检测（稳态标记版）")
    parser.add_argument("--model", type=str, required=False, default=None, help="YOLOv8 权重文件路径 (.pt)")
    parser.add_argument("--conf", type=float, default=0.25, help="检测置信度阈值")
    parser.add_argument("--pre-conf", type=float, default=0.05, help="记忆增强前的宽松阈值")
    parser.add_argument("--match-iou", type=float, default=0.3, help="轨迹匹配 IoU 阈值")
    parser.add_argument("--alpha", type=float, default=0.6, help="EMA 平滑系数 [0,1]")
    parser.add_argument("--min-stable", type=int, default=3, help="显示前所需连续稳定帧数")
    parser.add_argument("--max-lost", type=int, default=5, help="短暂丢失保留显示的最大帧数")
    parser.add_argument("--classes", type=int, nargs="*", default=None, help="只检测的类别 id 列表")
    parser.add_argument("--monitor", type=int, default=1, help="屏幕索引，1 为主屏")
    parser.add_argument("--downscale", type=float, default=1.0, help="捕获后缩放比例（<1 加速）")
    parser.add_argument("--show-fps", action="store_true", help="显示 FPS")
    parser.add_argument("--device", type=str, default=None, help="推理设备，如 'cuda:0' 或 'cpu'")
    parser.add_argument("--overlay", action="store_true", help="叠加到桌面显示")
    parser.add_argument("--click-through", action="store_true", help="叠加层启用点击穿透")
    parser.add_argument("--label-bg", action="store_true", help="为标签绘制背景块")
    parser.add_argument("--no-control", action="store_true", help="不显示控制浮窗")
    parser.add_argument("--overlay-mode", type=str, default="auto", choices=["auto", "color-key", "alpha"], help="叠加模式：auto/color-key/alpha")
    parser.add_argument("--overlay-alpha", type=float, default=0.4, help="alpha 模式整窗透明度 [0,1]")
    parser.add_argument("--mem-boost", type=float, default=0.3, help="前后帧记忆增强系数")
    parser.add_argument("--mem-iou", type=float, default=0.5, help="记忆匹配 IoU 阈值")
    parser.add_argument("--no-memory", action="store_true", help="不启用前后帧记忆增强")
    parser.add_argument("--empty-grace", type=int, default=120, help="整帧无检测的宽限帧数")
    parser.add_argument("--border-width", type=int, default=2, help="边框线宽（像素）")
    return parser.parse_args()


def launch_ui() -> Optional[dict]:
    """
    启动一个简易 Tkinter 界面以选择模型与参数
    返回:
        若用户点击开始，返回参数字典；否则返回 None
    """
    root = tk.Tk()
    root.title("YOLOv8 屏幕检测 - 启动向导")
    root.geometry("560x700")
    root.resizable(False, False)

    # 变量
    model_var = tk.StringVar(value="")
    conf_var = tk.DoubleVar(value=0.25)
    pre_conf_var = tk.DoubleVar(value=0.05)
    iou_var = tk.DoubleVar(value=0.3)
    alpha_var = tk.DoubleVar(value=0.6)
    min_stable_var = tk.IntVar(value=3)
    max_lost_var = tk.IntVar(value=5)
    classes_var = tk.StringVar(value="")
    monitor_var = tk.IntVar(value=1)
    downscale_var = tk.DoubleVar(value=1.0)
    show_fps_var = tk.BooleanVar(value=True)
    device_var = tk.StringVar(value="")
    overlay_var = tk.BooleanVar(value=True)
    click_var = tk.BooleanVar(value=True)
    labelbg_var = tk.BooleanVar(value=True)
    control_var = tk.BooleanVar(value=True)
    memory_var = tk.BooleanVar(value=True)
    mem_boost_var = tk.DoubleVar(value=0.3)
    mem_iou_var = tk.DoubleVar(value=0.5)
    empty_grace_var = tk.IntVar(value=120)
    overlay_mode_var = tk.StringVar(value="auto")
    overlay_alpha_var = tk.DoubleVar(value=0.4)
    border_width_var = tk.IntVar(value=2)

    result: Dict[str, object] = {}

    # 事件
    def choose_model():
        path = filedialog.askopenfilename(title="选择 YOLOv8 权重文件", filetypes=[("PyTorch Weights", "*.pt"), ("All Files", "*.*")])
        if path:
            model_var.set(path)

    def start():
        if not model_var.get():
            messagebox.showwarning("提示", "请先选择模型权重文件 (.pt)")
            return
        # 解析 classes
        classes_text = classes_var.get().strip()
        classes_list: Optional[List[int]] = None
        if classes_text:
            try:
                tokens = classes_text.replace(",", " ").split()
                classes_list = [int(t) for t in tokens]
            except Exception:
                messagebox.showwarning("提示", "类别填写有误，请使用逗号或空格分隔的数字，例如：0,2,5")
                return

        # 约束与收集
        alpha = float(alpha_var.get())
        if alpha < 0.0 or alpha > 1.0:
            messagebox.showwarning("提示", "EMA 系数需在 [0,1] 范围内")
            return
        ds = float(downscale_var.get())
        if ds <= 0.0:
            messagebox.showwarning("提示", "缩放比例需为正数，建议 0.5~1.0")
            return

        result.update({
            "model": model_var.get(),
            "conf": float(conf_var.get()),
            "pre_conf": float(pre_conf_var.get()),
            "match_iou": float(iou_var.get()),
            "alpha": alpha,
            "min_stable": int(min_stable_var.get()),
            "max_lost": int(max_lost_var.get()),
            "classes": classes_list,
            "monitor": int(monitor_var.get()),
            "downscale": ds,
            "show_fps": bool(show_fps_var.get()),
            "device": device_var.get().strip() or None,
            "overlay": bool(overlay_var.get()),
            "click_through": bool(click_var.get()),
            "label_bg": bool(labelbg_var.get()),
            "show_control": bool(control_var.get()),
            "use_memory": bool(memory_var.get()),
            "mem_boost": float(mem_boost_var.get()),
            "mem_iou": float(mem_iou_var.get()),
            "empty_grace": int(empty_grace_var.get()),
            "overlay_mode": overlay_mode_var.get(),
            "overlay_alpha": float(overlay_alpha_var.get()),
            "border_width": int(border_width_var.get()),
        })
        root.destroy()

    def quit_app():
        root.destroy()

    # 布局：内容使用可滚动区域，底部固定按钮栏
    container = ttk.Frame(root)
    container.pack(fill="both", expand=True)
    canvas = tk.Canvas(container, highlightthickness=0)
    vsb = ttk.Scrollbar(container, orient="vertical", command=canvas.yview)
    canvas.configure(yscrollcommand=vsb.set)
    vsb.pack(side="right", fill="y")
    canvas.pack(side="left", fill="both", expand=True)
    frm = ttk.Frame(canvas, padding=16)
    canvas.create_window((0, 0), window=frm, anchor="nw")
    def _on_cfg(event):
        canvas.configure(scrollregion=canvas.bbox("all"))
    frm.bind("<Configure>", _on_cfg)
    def _on_mousewheel(event):
        canvas.yview_scroll(int(-1 * (event.delta / 120)), "units")
    canvas.bind_all("<MouseWheel>", _on_mousewheel)

    ttk.Label(frm, text="模型权重 (.pt)").grid(row=0, column=0, sticky="w")
    ttk.Entry(frm, textvariable=model_var, width=40).grid(row=0, column=1, sticky="we", padx=8)
    ttk.Button(frm, text="选择...", command=choose_model).grid(row=0, column=2, sticky="w", padx=(2, 0))

    ttk.Label(frm, text="置信度阈值").grid(row=1, column=0, sticky="w")
    ttk.Scale(frm, from_=0.0, to=1.0, variable=conf_var, orient="horizontal").grid(row=1, column=1, columnspan=2, sticky="we", padx=8)
    ttk.Label(frm, text="前置阈值").grid(row=2, column=0, sticky="w")
    ttk.Scale(frm, from_=0.0, to=1.0, variable=pre_conf_var, orient="horizontal").grid(row=2, column=1, columnspan=2, sticky="we", padx=8)

    ttk.Label(frm, text="匹配 IoU").grid(row=3, column=0, sticky="w")
    ttk.Scale(frm, from_=0.0, to=1.0, variable=iou_var, orient="horizontal").grid(row=3, column=1, columnspan=2, sticky="we", padx=8)

    ttk.Label(frm, text="EMA 平滑系数").grid(row=4, column=0, sticky="w")
    ttk.Scale(frm, from_=0.0, to=1.0, variable=alpha_var, orient="horizontal").grid(row=4, column=1, columnspan=2, sticky="we", padx=8)

    ttk.Label(frm, text="稳定显示帧数").grid(row=5, column=0, sticky="w")
    ttk.Spinbox(frm, from_=1, to=30, textvariable=min_stable_var, width=8).grid(row=5, column=1, sticky="w", padx=8)

    ttk.Label(frm, text="丢失保留帧数").grid(row=6, column=0, sticky="w")
    ttk.Spinbox(frm, from_=1, to=60, textvariable=max_lost_var, width=8).grid(row=6, column=1, sticky="w", padx=8)

    ttk.Label(frm, text="类别过滤（可选）").grid(row=7, column=0, sticky="w")
    ttk.Entry(frm, textvariable=classes_var, width=30).grid(row=7, column=1, columnspan=2, sticky="we", padx=8)
    ttk.Label(frm, text="示例：0 2 5 或 0,2,5").grid(row=8, column=1, columnspan=2, sticky="w", padx=8)

    ttk.Label(frm, text="屏幕索引").grid(row=9, column=0, sticky="w")
    ttk.Spinbox(frm, from_=1, to=8, textvariable=monitor_var, width=8).grid(row=9, column=1, sticky="w", padx=8)

    ttk.Label(frm, text="缩放比例").grid(row=10, column=0, sticky="w")
    ttk.Entry(frm, textvariable=downscale_var, width=8).grid(row=10, column=1, sticky="w", padx=8)
    ttk.Label(frm, text="建议 0.5~1.0，越小越快").grid(row=10, column=2, sticky="w")

    ttk.Checkbutton(frm, text="显示 FPS", variable=show_fps_var).grid(row=11, column=1, sticky="w", padx=8)

    ttk.Label(frm, text="设备（可选）").grid(row=12, column=0, sticky="w")
    ttk.Entry(frm, textvariable=device_var, width=12).grid(row=12, column=1, sticky="w", padx=8)
    ttk.Label(frm, text="示例：cuda:0 或 cpu").grid(row=12, column=2, sticky="w")

    # 叠加与控制选项
    ttk.Label(frm, text="叠加与控制选项").grid(row=13, column=0, sticky="w", pady=(8, 0))
    ttk.Checkbutton(frm, text="桌面叠加显示", variable=overlay_var).grid(row=13, column=1, sticky="w", padx=8)
    ttk.Checkbutton(frm, text="点击穿透", variable=click_var).grid(row=14, column=1, sticky="w", padx=8)
    ttk.Checkbutton(frm, text="标签背景块", variable=labelbg_var).grid(row=15, column=1, sticky="w", padx=8)
    ttk.Checkbutton(frm, text="显示控制浮窗", variable=control_var).grid(row=16, column=1, sticky="w", padx=8)

    # 记忆增强选项
    ttk.Label(frm, text="前后帧记忆").grid(row=17, column=0, sticky="w", pady=(8, 0))
    ttk.Checkbutton(frm, text="启用记忆增强", variable=memory_var).grid(row=17, column=1, sticky="w", padx=8)
    ttk.Label(frm, text="记忆增强系数").grid(row=18, column=0, sticky="w")
    ttk.Scale(frm, from_=0.0, to=0.5, variable=mem_boost_var, orient="horizontal").grid(row=18, column=1, columnspan=2, sticky="we", padx=8)
    ttk.Label(frm, text="记忆匹配 IoU").grid(row=19, column=0, sticky="w")
    ttk.Scale(frm, from_=0.0, to=1.0, variable=mem_iou_var, orient="horizontal").grid(row=19, column=1, columnspan=2, sticky="we", padx=8)
    ttk.Label(frm, text="空帧宽限（帧）").grid(row=20, column=0, sticky="w")
    ttk.Spinbox(frm, from_=0, to=600, textvariable=empty_grace_var, width=8).grid(row=20, column=1, sticky="w", padx=8)
    ttk.Label(frm, text="叠加模式").grid(row=21, column=0, sticky="w")
    ttk.Combobox(frm, textvariable=overlay_mode_var, values=["auto", "color-key", "alpha"], state="readonly").grid(row=21, column=1, sticky="we", padx=8)
    ttk.Label(frm, text="整窗透明度").grid(row=22, column=0, sticky="w")
    ttk.Scale(frm, from_=0.05, to=1.0, variable=overlay_alpha_var, orient="horizontal").grid(row=22, column=1, columnspan=2, sticky="we", padx=8)
    ttk.Label(frm, text="边框线宽").grid(row=23, column=0, sticky="w")
    ttk.Spinbox(frm, from_=1, to=10, textvariable=border_width_var, width=8).grid(row=23, column=1, sticky="w", padx=8)

    # 底部按钮栏固定显示
    btn_bar = ttk.Frame(root)
    btn_bar.pack(side="bottom", fill="x", pady=8)
    ttk.Button(btn_bar, text="开始检测", command=start).pack(side="left", padx=12)
    ttk.Button(btn_bar, text="退出", command=quit_app).pack(side="left", padx=12)

    for i in range(3):
        frm.columnconfigure(i, weight=1)

    root.mainloop()
    return result if result else None


def main() -> None:
    """
    启动稳态屏幕检测程序
    返回:
        无
    """
    args = parse_args()
    if args.model is None:
        ui_params = launch_ui()
        if not ui_params:
            return
        detector = StableScreenDetector(
            model_path=ui_params["model"],
            conf_threshold=ui_params["conf"],
            pre_conf=ui_params["pre_conf"],
            iou_match_threshold=ui_params["match_iou"],
            ema_alpha=ui_params["alpha"],
            min_stable_frames=ui_params["min_stable"],
            max_lost_frames=ui_params["max_lost"],
            memory_boost=ui_params["mem_boost"],
            memory_iou=ui_params["mem_iou"],
            use_memory=ui_params["use_memory"],
            empty_grace_frames=ui_params["empty_grace"],
            classes=ui_params["classes"],
            monitor_index=ui_params["monitor"],
            downscale=ui_params["downscale"],
            show_fps=ui_params["show_fps"],
            device=ui_params["device"],
            overlay=ui_params.get("overlay", True),
            overlay_click_through=ui_params.get("click_through", True),
            label_bg=ui_params.get("label_bg", True),
            show_control=ui_params.get("show_control", True),
            overlay_mode=ui_params.get("overlay_mode", "auto"),
            overlay_alpha=ui_params.get("overlay_alpha", 0.4),
            border_width=ui_params.get("border_width", 2),
        )
        detector.run()
    else:
        detector = StableScreenDetector(
            model_path=args.model,
            conf_threshold=args.conf,
            pre_conf=args.pre_conf,
            iou_match_threshold=args.match_iou,
            ema_alpha=args.alpha,
            min_stable_frames=args.min_stable,
            max_lost_frames=args.max_lost,
            memory_boost=args.mem_boost,
            memory_iou=args.mem_iou,
            use_memory=(not args.no_memory),
            empty_grace_frames=args.empty_grace,
            classes=args.classes,
            monitor_index=args.monitor,
            downscale=args.downscale,
            show_fps=args.show_fps,
            device=args.device,
            overlay=args.overlay,
            overlay_click_through=args.click_through,
            label_bg=args.label_bg or False,
            show_control=(not args.no_control),
            overlay_mode=args.overlay_mode,
            overlay_alpha=args.overlay_alpha,
            border_width=args.border_width,
        )
        detector.run()


if __name__ == "__main__":
    main()

