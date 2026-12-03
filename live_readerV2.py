
import sys
import h5py
import cv2
import numpy as np
import pandas as pd
import pyqtgraph as pg
from PySide6 import QtCore, QtGui, QtWidgets
from PySide6.QtCore import Signal
import time
#from PyQt6.QtWidgets import (QApplication, QMainWindow,
#                            QWidget, QVBoxLayout, 
#                            QSlider, QLabel)

#---Config----
SNOUT_NODE = 0
BEHIND_HEAD = 1
MID_BODY1 = 2
MID_BODY2 = 3
MID_BODY3 = 4
MID_BODY4 = 5
MID_BODY5 = 6
TAIL = 7
END_TAIL = 8

X_COORD = 0
Y_COORD = 1

FISH_ZERO = 0
FISH_ONE = 1

PPU = 1
SMOOTH_WIN = 40
FISH_COLORS = [(255, 120, 0), (0, 170, 255)] #[(Orange), (Blue)]
LEEWAY_MIN_SPEED = 60 #<-- all in frames btw
LEEWAY_SMOOTH = 5
QUIVER_WIN_SEC = 0.5  #measuring shake amplitude and frequency
QUIVER_MIN_AMP = 2.0 #filters small amps
#---

def angle_wrap(x):
    return(x + 180) % 360 - 180

def get_tracks(file_path):
    with h5py.File(file_path, "r") as f:
        locs = f["tracks"][:].T
        names = [n.decode() if isinstance(n, bytes) else n for n in f["node_names"][:]]
        n_frames, n_nodes, _ ,n_tracks = locs.shape
        flat = pd.DataFrame(locs.reshape(n_frames, -1))
        flat = flat.interpolate(limit_direction="both")
        return flat.to_numpy().reshape(locs.shape), names

def smoove(x, win):
    if win <= 1:
        return x
    k = np.ones(win) / win
    return np.convolve(np.pad(x, (win // 2, win - 1 - win // 2),
            mode="edge"),k,mode="valid")

def smoove_angle(deg, win):
    rad = np.radians(deg)
    sin_avg = smoove(np.sin(rad), win)
    cos_avg = smoove(np.cos(rad), win)
    return np.degrees(np.arctan2(sin_avg, cos_avg))

def compute_speed(centroid, fps, smooth_window=1):
    n_frames = centroid.shape[0]
    n_fish = centroid.shape[2]

    speed = np.zeros((n_frames, n_fish))

    for fish in range(n_fish):
        x = centroid[:, X_COORD, fish]
        y = centroid[:, Y_COORD, fish]

        dx = np.diff(x)
        dy = np.diff(y)

        distance_Per_Frame =  np.sqrt(dx**2 + dy**2)

        speed_Per_Second = distance_Per_Frame * fps

        speed_Per_Second = smoove(speed_Per_Second, smooth_window)

        speed[1:, fish] = speed_Per_Second

    return speed

def compute_heading(locs, head_node, body_node):
    n_frames = locs.shape[0]
    n_fish = locs.shape[3]

    heading = np.zeros((n_frames,n_fish))

    for fish in range(n_fish):
        head_x = locs[:, head_node, X_COORD, fish]
        head_y = locs[:, head_node, Y_COORD, fish]
        body_x = locs[:, body_node, X_COORD, fish]
        body_y = locs[:, body_node, Y_COORD, fish]

        dx = head_x - body_x
        dy = head_y - body_y

        angle_Degrees = np.degrees(np.arctan2(dy, dx))

        heading[:, fish] = smoove_angle((angle_Degrees),SMOOTH_WIN)

    return heading

def compute_distance(centroid):
    fish0_x = centroid[:, X_COORD, FISH_ZERO]
    fish0_y = centroid[:, Y_COORD, FISH_ZERO]

    fish1_x = centroid[:, X_COORD, FISH_ONE]
    fish1_y = centroid[:, Y_COORD, FISH_ONE]

    dx = fish1_x - fish0_x
    dy = fish1_y - fish0_y

    distance_from_fish = np.sqrt(dx**2 + dy**2)

    return distance_from_fish

def compute_leeway(centroid, heading, speed, smooth_window, min_speed):
    n_frames,_ ,n_fish = centroid.shape
    leeway = np.full((n_frames, n_fish), np.nan)

    for fish in range(n_fish):
        x = smoove(centroid[:, X_COORD, fish], smooth_window)
        y = smoove(centroid[:, Y_COORD, fish], smooth_window)

        dx = np.gradient(x)
        dy = np.gradient(y)

        course = np.degrees(np.arctan2(dy, dx))

        fish_leeway = angle_wrap(course - heading[:, fish])

        fish_leeway[speed[:, fish] < min_speed] = np.nan

        leeway[:, fish] = fish_leeway

    return leeway

def compute_relpos(cent, heading, fish0=FISH_ZERO, fish1=FISH_ONE):
    dist = cent[:, :,fish0] - cent[:, :, fish1]
    h = np.radians(heading[:, fish1])
    along = dist[:, 0] * np.cos(h) + dist[:, 1] * np.sin(h)
    side = -dist[:, 0] * np.sin(h) + dist[:, 1] * np.cos(h)
    return along, side

def compute_bend(locs, a, b, c):
    seg1 = locs[:, b, :, :] - locs[:, a, :, :]
    seg2 = locs[:, c, :, :] - locs[:, b, :, :]
    ang1 = np.degrees(np.arctan2(seg1[:, 1], seg1[:, 0]))
    ang2 = np.degrees(np.arctan2(seg2[:, 1], seg2[:, 0]))
    return angle_wrap(ang2 - ang1) 

def compute_quiver(bend, fps, win_sec=0.5, min_amp=2.0):
    n_frames, n_fish = bend.shape
    win = max(3, int(win_sec * fps))
    amp = np.zeros((n_frames, n_fish))
    freq = np.full((n_frames, n_fish), np.nan)
    for fish in range(n_fish):
        x = bend[:, fish] - smoove(bend[:, fish], max(3, int(fps)))
        amp[:, fish] = np.sqrt(smoove(x**2, win))
        crossings = (np.diff(np.sign(x), prepend=0) != 0).astype(float)
        f = smoove(crossings, win) * fps / 2      
        f[amp[:, fish] < min_amp] = np.nan       
        freq[:, fish] = f
    return amp, freq

def compute_metrics(locs, fps):
    n_frames = locs.shape[0]
    cent = locs.mean(axis=1)
    cent = cent / PPU


    speed = compute_speed(cent, fps, SMOOTH_WIN)
    heading = compute_heading(locs, MID_BODY1, MID_BODY4)
    leeway = compute_leeway(cent, heading, speed, LEEWAY_SMOOTH, LEEWAY_MIN_SPEED)

    along, side = compute_relpos(cent, heading, FISH_ONE, FISH_ZERO)
    bend = compute_bend(locs, BEHIND_HEAD, MID_BODY2, TAIL)
    quiver_amp, quiver_freq = compute_quiver(bend, fps, QUIVER_WIN_SEC, QUIVER_MIN_AMP)


    vec = cent[:, :,FISH_ONE] - cent[:, :, FISH_ZERO]
    distance = compute_distance(cent)
    bearing = np.degrees(np.arctan2(vec[:, 1], vec[:, 0]))

    return dict(
        cent=cent,
        speed=speed,
        heading=heading,
        distance=distance,
        along=along,
        side=side,
        bend=bend,
        quiver_amp=quiver_amp,
        quiver_freq=quiver_freq,
        leeway=leeway,
        bearing_rel=angle_wrap(bearing - heading[:, 0])

    )

class VideoWorker(QtCore.QThread):
    frame_ready = QtCore.Signal(QtGui.QImage, int)
    reached_end = QtCore.Signal()

    def __init__(self, video_path, fps, n_frames, locs, colors, max_w=960):
        super().__init__()
        self.video_path = video_path
        self.fps = fps
        self.n_frames = n_frames
        self.locs = locs
        self.colors = colors
        self.max_w = max_w
        self.running = True
        self.playing = False
        self.seek_to = None
        self.idx = -1
        self._resync = False
        self.speed = 1.0 #<--- play with this to change the speed but also add interactive speed change later

    def play(self):
        if self.idx >= self.n_frames - 1:
            self.seek_to = 0
        self._resync = True
        self.playing = True

    def pause(self):
        self.playing = False

    def seek(self, i):
        self.seek_to = int(i)

    def stop(self):
        self.running = False
        self.wait()

    def vid_speed(self, set):
        self.speed = set
        self._resync = True

    def _emit(self, img, idx):
        h, w = img.shape[:2]
        s = min(1.0, self.max_w / w)
        if s < 1.0:
            img = cv2.resize(img, (int(w * s), int(h * s)), interpolation=cv2.INTER_AREA)
        if self.locs is not None and idx < len(self.locs):
            for i in range(2):
                col = tuple(int(c) for c in self.colors[i][::-1])
                for n in range(self.locs.shape[1]):
                    x, y = self.locs[idx, n, :, i]
                    cv2.circle(img, (int(x * s), int(y * s)), 3, col, -1)
        rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        h, w, ch = rgb.shape
        qimg = QtGui.QImage(rgb.data, w, h, ch * w, QtGui.QImage.Format.Format_RGB888).copy()
        self.frame_ready.emit(qimg, idx)

    def run(self):
        cap = cv2.VideoCapture(self.video_path)  
        t0, start = time.perf_counter(), 0
        while self.running:
            target = self.seek_to
            if target is not None:                 
                self.seek_to = None
                if target != self.idx + 1:
                    cap.set(cv2.CAP_PROP_POS_FRAMES, target)
                ok, img = cap.read()
                if ok:
                    self.idx = target
                    self._emit(img, target)
                t0, start = time.perf_counter(), self.idx
                continue

            if self._resync:
                self._resync = False
                t0, start = time.perf_counter(), self.idx

            if self.playing:
                want = start + int((time.perf_counter() - t0) * self.fps * self.speed)
                if want >= self.n_frames:
                    self.playing = False
                    self.reached_end.emit()
                elif want > self.idx:
                    if want - self.idx > 60:       
                        cap.set(cv2.CAP_PROP_POS_FRAMES, want)
                        self.idx = want - 1
                    else:                    
                        while self.idx < want - 1 and cap.grab():
                            self.idx += 1
                    ok, img = cap.read()
                    if ok:
                        self.idx += 1
                        self._emit(img, self.idx)
                    else:
                        self.playing = False
                        self.reached_end.emit()
                    continue
            self.msleep(2)
        cap.release()                            

class Dashboard(QtWidgets.QWidget):
    def __init__(self, video_path, file_path, parent = None):
        super().__init__(parent)
        self.setWindowTitle("Fish Playback")
        self.resize(1500, 800)                      

        cap = cv2.VideoCapture(video_path)
        self.fps = cap.get(cv2.CAP_PROP_FPS) or 30  
        self.n_video = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        cap.release()

        if(file_path != "default_view"):
            self.locs, self.node_names = get_tracks(file_path)
        else:
            self.locs = np.zeros((self.n_video,9,2,2))

        self.video_path = video_path
        self.n_frames = min(self.n_video, self.locs.shape[0])
        self.m = compute_metrics(self.locs, self.fps)
        self.t = np.arange(self.locs.shape[0]) / self.fps
        self.frame = 0
        self.playing = False

        self._model_ui()

        self.worker = VideoWorker(video_path, self.fps, self.n_frames, self.locs, FISH_COLORS)
        self.worker.frame_ready.connect(self.on_frame)
        self.worker.reached_end.connect(self.on_end)
        self.worker.start()
        self.worker.seek(0)
        print("video frames:", self.n_video, "| track frames:", self.locs.shape[0], "| fps:",self.fps)

    def _model_ui(self):

        root = QtWidgets.QHBoxLayout(self)
        left = QtWidgets.QVBoxLayout()
        self.video_label = QtWidgets.QLabel()
        self.video_label.setMinimumSize(600, 400)
        self.video_label.setAlignment(QtCore.Qt.AlignmentFlag.AlignCenter)
        self.video_label.setSizePolicy(QtWidgets.QSizePolicy.Policy.Ignored,
                                        QtWidgets.QSizePolicy.Policy.Ignored)
        
        left.addWidget(self.video_label, 1)

        controls = QtWidgets.QHBoxLayout()
        self.btn = QtWidgets.QPushButton("Play")
        self.slider = QtWidgets.QSlider(QtCore.Qt.Orientation.Horizontal, self)
        self.dropdown = QtWidgets.QComboBox()
        self.lbl = QtWidgets.QLabel("0.00 s")

        controls.addWidget(self.btn)

        for label, sets in [("0.25x", 0.25), ("0.5x", 0.5), ("1x", 1.0), ("2x", 2.0)]:
            self.dropdown.addItem(label, sets)
        self.dropdown.setCurrentIndex(2)
        self.dropdown.currentIndexChanged.connect(
            lambda: self.worker.vid_speed(self.dropdown.currentData()))

        controls.addWidget(self.dropdown)
        self.btn.clicked.connect(self._toggle)

        self.slider.setRange(0, self.n_frames - 1)
        self.slider.valueChanged.connect(self._slider_moved)


        controls.addWidget(self.slider, 1)
        controls.addWidget(self.lbl)

        left.addLayout(controls)
        root.addLayout(left, 3)

        gl = pg.GraphicsLayoutWidget()
        root.addWidget(gl, 2)
        pens = [pg.mkPen(c, width=2) for c in FISH_COLORS]

    
        self.dots = []

        for i in range(2):
            d = pg.ScatterPlotItem(size=12, brush=pg.mkBrush(FISH_COLORS[i]))
            self.dots.append(d)
 
        self.cursors = []

        pos_pens = [pg.mkPen("w", width=2), pg.mkPen("c", width=2)]

        #self._time_plot(gl, "Speed", "units/s", [self.m["speed"][:, 0], self.m["speed"][:, 1]], pens)
        #self._time_plot(gl, "Distance between fish", "units", [self.m["distance"]], [pg.mkPen("w", width=2)])
        #self._time_plot(gl, "Heading (deg)", "deg", [self.m["heading"][:,0], self.m["heading"][:,1]], pens)
        #self._time_plot(gl, "Angle between fih (deg)", "deg", [self.m["bearing_rel"]], [pg.mkPen("c", width=2)])
        #self._time_plot(gl, "Leeway (deg)", "deg", self.m["leeway"][:, 0], self.m["leeway"][:, 1]], pens)


        self._time_plot(gl, "Male position relative to female (along, side)", "units", [self.m["along"], self.m["side"]], pos_pens)
        self._time_plot(gl, "Body bend (deg)", "deg", [self.m["bend"][:, 0], self.m["bend"][:, 1]], pens)
        self._time_plot(gl, "Shake amplitude (deg)", "deg", [self.m["quiver_amp"][:, 0], self.m["quiver_amp"][:, 1]], pens)
        self._time_plot(gl, "Shake frequency (Hz)", "Hz", [self.m["quiver_freq"][:, 0], self.m["quiver_freq"][:, 1]], pens)



    def _time_plot(self, gl, title, unit, series, pens, dots=False):
        gl.nextRow()
        p = gl.addPlot(title=title)
        p.setLabel("left", unit)
        p.setLabel("bottom", "time (s)")
        for s, pen in zip(series, pens):
            if dots:
                p.plot(self.t, s, pen=None, symbol="o", symbolSize=2,
                   symbolPen=None, symbolBrush=pen.color())
            else:
                p.plot(self.t, s, pen=pen, connect="finite")

        cur = pg.InfiniteLine(angle=90, pen=pg.mkPen("r", width=2))
        p.addItem(cur)
        self.cursors.append(cur)
      
        p.scene().sigMouseClicked.connect(lambda ev, p=p: self._seek_click(ev, p))

    def _toggle(self):
        self.playing = not self.playing
        self.btn.setText("Pause" if self.playing else "Play")
        if self.playing:
            self.worker.play()
        else:
            self.worker.pause()

    def on_end(self):
        self.playing = False
        self.btn.setText("Play")
    
    def _slider_moved(self, v):
        self.worker.seek(v)

    def _seek_click(self, ev, plot):
        if plot.sceneBoundingRect().contains(ev.scenePos()) and plot is not None:
            x = plot.vb.mapSceneToView(ev.scenePos()).x()
            self.worker.seek(int(np.clip(x * self.fps, 0, self.n_frames - 1)))

    def on_frame(self, qimg, idx):
        self.frame = idx
        pix = QtGui.QPixmap.fromImage(qimg).scaled(
            self.video_label.size(),
            QtCore.Qt.AspectRatioMode.KeepAspectRatio,
            QtCore.Qt.TransformationMode.FastTransformation)
        self.video_label.setPixmap(pix)

        self.slider.blockSignals(True)  
        self.slider.setValue(idx)
        self.slider.blockSignals(False)

        tnow = self.t[idx]
        for c in self.cursors:
            c.setValue(tnow)
        s = max(0, idx - int(self.fps * 10))
        total_seconds = self.n_frames/ self.fps
        for i in range(2):
            self.dots[i].setData([self.m["cent"][idx, 0, i]], [self.m["cent"][idx, 1, i]])
        self.lbl.setText(f"{tnow:.2f} / {total_seconds:.2f} s")
    
    def closeEvent(self, event):
        self.worker.stop()
        event.accept()

if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("improper argument count")
        sys.exit(1)

    app = QtWidgets.QApplication(sys.argv)

    argv1 = sys.argv[1]
    argv2 = sys.argv[2] if len(sys.argv) > 2 else "default_view"

    win = Dashboard(argv1, argv2)
    win.show()

    sys.exit(app.exec())
    